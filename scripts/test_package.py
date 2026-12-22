"""Run with python -B -m unittest discover -s scripts -p test_package.py."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

import package


class Deployment(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.prefix = self.home / "deploy"
        self.zig = self.home / "zig"
        self.out = self.home / "packages"
        for path in ("bin/infer", "bin/infer-zig", "lib/libzig_ml.so", "bin/infer.exe",
                     "bin/infer-zig.exe", "lib/zig_ml.lib", "bin/zig_ml.dll",
                     "include/zig_ml.h", "bin/ignore.pdb", "bin/unrelated.dll"):
            target = self.prefix / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((package.ROOT / path).read_bytes() if path.endswith(".h") else b"test")
        for path in ("LICENSE", "lib/libc/mingw/COPYING", "lib/libc/glibc/LICENSES"):
            target = self.zig / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"test license")
        self.version = (package.ROOT / ".zigversion").read_text().strip()
        for patch in (mock.patch.object(package, "check_library"),
                      mock.patch.object(package.platform, "machine", return_value="x86_64"),
                      mock.patch.object(package.platform, "system", return_value="Linux")):
            patch.start()
            self.addCleanup(patch.stop)

    def create(self, out=None, backend="cpu", signed=False):
        # Exercise the exact command protocol, without accessing any secrets.
        key = self.home / "unused-key" if signed else None
        responses = [self.version, b"-----BEGIN SSH SIGNATURE-----\nmock\n"]
        with mock.patch.object(subprocess, "check_output", side_effect=responses) as invoke:
            result = package.create(self.prefix, backend, self.zig, out or self.out, key)
            if signed:
                invoke.assert_called_with(
                    ["ssh-keygen", "-Y", "sign", "-f", key.resolve(), "-n", package.NAMESPACE, "-"],
                    input=result.with_suffix(".zip.sha256").read_bytes())
            else:
                self.assertEqual(invoke.call_count, 1)
        return result

    def test_deterministic_allowlist_and_modes(self):
        first = self.create()
        (self.prefix / "bin/infer").touch()
        second = self.create(self.home / "other")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(package.verify(first, allow_unsigned=True), package.sha256(first.read_bytes()))
        with zipfile.ZipFile(first) as archive:
            self.assertNotIn("bin/ignore.pdb", archive.namelist())
            self.assertNotIn("bin/unrelated.dll", archive.namelist())
            self.assertEqual(archive.getinfo("bin/infer").external_attr >> 16 & 0o777, 0o755)
            self.assertIn("licenses/glibc.txt", archive.namelist())
            self.assertIn("tests/models/demo.onnx", archive.namelist())
            self.assertEqual(json.loads(archive.read("manifest.json"))["abi"], 1)

    def test_windows_cuda_layout(self):
        with mock.patch.object(package.platform, "system", return_value="Windows"):
            path = self.create(backend="cuda")
        package.verify(path, allow_unsigned=True)
        with zipfile.ZipFile(path) as archive:
            self.assertIn("lib/zig_ml.lib", archive.namelist())
            self.assertIn("licenses/mingw-w64.txt", archive.namelist())
            self.assertEqual(json.loads(archive.read("manifest.json"))["backend"], "cuda")

    def test_header_mismatch_and_missing_library(self):
        header = self.prefix / "include/zig_ml.h"
        original = header.read_bytes()
        header.write_bytes(b"old header")
        with self.assertRaisesRegex(ValueError, "header differs"):
            self.create()
        header.write_bytes(original)
        (self.prefix / "lib/libzig_ml.so").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.create()

    def test_existing_package_is_never_overwritten(self):
        first = self.create()
        with self.assertRaises(FileExistsError):
            self.create()
        package.verify(first, allow_unsigned=True)

    def test_default_verification_refuses_unsigned(self):
        with self.assertRaisesRegex(ValueError, "Signature"):
            package.verify(self.create())

    def test_signature_policy_and_verifier_failure(self):
        path = self.create(signed=True)
        with self.assertRaisesRegex(ValueError, "signed packages"):
            package.verify(path, allow_unsigned=True)
        trusted = self.home / "signers"
        with mock.patch.object(subprocess, "run") as invoke:
            package.verify(path, allowed_signers=trusted, identity="tester")
            invoke.assert_called_with(
                ["ssh-keygen", "-Y", "verify", "-f", trusted.resolve(), "-I", "tester",
                 "-n", package.NAMESPACE, "-s", path.with_suffix(".zip.sha256.sig").resolve()],
                input=path.with_suffix(".zip.sha256").read_bytes(), check=True)
            invoke.side_effect = subprocess.CalledProcessError(1, "ssh-keygen")
            with self.assertRaises(subprocess.CalledProcessError):
                package.verify(path, allowed_signers=trusted, identity="tester")

    def test_modified_archive_fails_even_with_rewritten_checksum(self):
        path = self.create()
        with zipfile.ZipFile(path) as archive:
            files = {member: archive.read(member) for member in archive.namelist()}
        files["bin/infer"] = b"changed"
        path.write_bytes(package.zip_bytes(files))
        with self.assertRaisesRegex(ValueError, "checksum"):
            package.verify(path, allow_unsigned=True)
        for message in ("Manifest", "Unexpected"):
            data = package.zip_bytes(files)
            path.write_bytes(data)
            path.with_suffix(".zip.sha256").write_bytes(
                f"{package.sha256(data)}  {path.name}\n".encode())
            with self.assertRaisesRegex(ValueError, message):
                package.verify(path, allow_unsigned=True)
            files["../file"] = b"unexpected"


if __name__ == "__main__":
    unittest.main()
