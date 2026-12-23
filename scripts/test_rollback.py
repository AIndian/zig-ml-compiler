"""Check the rollback preconditions and child isolation without loading any native library."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest
from unittest import mock

import package
import rollback


class Rollback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = "linux-x86_64"
        self.signers = self.root / "signers"
        self.signers.write_bytes(b"fixture policy")
        self.new = self.archive("1.0.0-dev")
        self.old = self.archive("0.5.0-dev")
        for name in ("host_target", "install", "exercise"):
            patch = mock.patch.object(rollback, name)
            setattr(self, name, patch.start())
            self.addCleanup(patch.stop)
        self.host_target.return_value = self.target

    def archive(self, version):
        path = self.root / f"zig-ml-compiler-{version}-{self.target}-cuda.zip"
        names = (*package.COMMON, *package.INSTALL[self.target], package.RUNTIME_LICENSE[self.target][0])
        files = {name: b"fixture" for name in names}
        files["manifest.json"] = package.manifest(files, self.target, "cuda", version, "0.17.1")
        data = package.zip_bytes(files)
        path.write_bytes(data)
        path.with_suffix(".zip.sha256").write_bytes(f"{package.sha256(data)}  {path.name}\n".encode())
        path.with_suffix(".zip.sha256.sig").write_bytes(b"fixture signature")
        return path

    def drill(self):
        return rollback.drill(self.root, self.new, self.old, "1.0.0-dev", "0.5.0-dev",
                              "cuda", self.signers, "fixture")

    def test_previous_signature_required_before_either_install(self):
        self.old.with_suffix(".zip.sha256.sig").unlink()
        with mock.patch.object(subprocess, "run"), self.assertRaisesRegex(ValueError, "Signature"):
            self.drill()
        self.install.assert_not_called()

    def test_platform_backend_version_and_direction(self):
        for version, target, backend in [("1.0.0", self.target, "cuda"),
                                         ("1.0.0-dev", self.target, "cpu"),
                                         ("1.0.0-dev", "windows-x86_64", "cuda")]:
            with self.assertRaisesRegex(ValueError, "Wrong version"):
                rollback.verify_archive(self.new, version, target, backend, {})
        with self.assertRaisesRegex(ValueError, "lower"):
            rollback.drill(self.root, self.old, self.new, "0.5.0-dev", "1.0.0-dev",
                           "cuda", self.signers, "fixture")
        self.install.assert_not_called()

    def test_mismatched_abi_is_rejected(self):
        with mock.patch.object(package, "ABI", 2):
            self.old = self.archive("0.5.0-dev")
        with mock.patch.object(subprocess, "run"), self.assertRaisesRegex(ValueError, "Manifest"):
            self.drill()
        self.install.assert_not_called()

    def test_accepted_tamper_blocks_execution(self):
        with mock.patch.object(subprocess, "run"), self.assertRaises(ValueError):
            self.drill()
        self.install.assert_not_called()

    def test_install_and_fallback_order(self):
        # Both originals pass, the altered copy fails and the original passes again.
        reject = subprocess.CalledProcessError(255, "ssh-keygen")
        with mock.patch.object(subprocess, "run", side_effect=[None, None, reject, None]):
            record = self.drill()
        self.assertTrue(record["tamper_rejected"])
        self.assertEqual(self.exercise.call_args_list, [
            mock.call(self.root / "candidate", self.target, "cuda"),
            mock.call(self.root / "candidate", self.target, "cuda", hide_gpu=True),
            mock.call(self.root / "previous", self.target, "cuda"),
        ])


class Isolation(unittest.TestCase):
    def test_cuda_hidden_only_in_children(self):
        results = [subprocess.CompletedProcess([], 1, "", "zig-ml error 6 (NoCudaDevice)"),
                   subprocess.CompletedProcess([], 0, "Predictions: [7.5, -2.5]", ""),
                   subprocess.CompletedProcess([], 0, "Predictions: { 7.5, -2.5 }", "")]
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), \
                mock.patch.object(subprocess, "run", side_effect=results) as run:
            rollback.exercise(Path("demo"), "windows-x86_64", "cuda", hide_gpu=True)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            for cmd in run.call_args_list:
                self.assertEqual(cmd.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "-1")

    def test_failed_cuda_must_not_expose_output(self):
        bad = subprocess.CompletedProcess([], 1, "stale", "zig-ml error 6 (NoCudaDevice)")
        with mock.patch.object(subprocess, "run", return_value=bad), self.assertRaises(ValueError):
            rollback.exercise(Path("demo"), "linux-x86_64", "cuda", hide_gpu=True)
