"""Verify two signed installations, exercise CPU fallback and restore the older one."""
import argparse
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import package


TEST_ID = "zig-ml-disposable-test"
DEMO = "tests/models/demo.onnx"


def host_target():
    target = platform.system().lower() + "-x86_64"
    if platform.machine().lower() not in ("amd64", "x86_64") or target not in package.INSTALL:
        raise ValueError("Expected Windows or Linux on x86-64")
    return target


def version_number(value):
    if not re.fullmatch(package.VERSION, value):
        raise ValueError("Invalid package version")
    return tuple(map(int, value.split("-")[0].split(".")))


def verify_archive(path, version, target, backend, policy):
    if path.name != f"zig-ml-compiler-{version}-{target}-{backend}.zip":
        raise ValueError("Wrong version, platform or backend")
    digest = package.verify(path, **policy)
    data = package.read_file(path)
    if package.sha256(data) != digest:
        raise ValueError("Archive changed during verification")
    # Only these in-memory bytes can be installed. Never reopen the source to extract.
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        meta = json.loads(z.read("manifest.json"))
    if (meta["version"], meta["target"], meta["backend"], meta["abi"]) != (
            version, target, backend, package.ABI):
        raise ValueError("Incompatible manifest")
    info = dict(version=version, abi=meta["abi"], zig=meta["zig"], archive_sha256=digest,
                library_sha256=meta["sha256"][package.INSTALL[target][2]],
                demo_sha256=meta["sha256"][DEMO])
    return data, info


def check_tamper(path, data, scratch, policy):
    # Change the archive AND update its checksum. Only the original signature remains.
    scratch.mkdir()
    altered = scratch / path.name
    altered.write_bytes(data + b"x")
    digest = package.sha256(altered.read_bytes())
    altered.with_suffix(".zip.sha256").write_bytes(f"{digest}  {path.name}\n".encode("ascii"))
    altered.with_suffix(".zip.sha256.sig").write_bytes(
        package.read_file(path.with_suffix(".zip.sha256.sig")))
    print("Negative check. Expect one signature verification failure for the tampered copy.", flush=True)
    try:
        package.verify(altered, **policy)
    except subprocess.CalledProcessError as err:
        # OpenSSH can report -1 as 255 on Linux or unsigned 32-bit -1 on Windows.
        if err.returncode in (1, 255, 0xffffffff):
            package.verify(path, **policy)
            return
        raise
    raise ValueError("Rewritten checksum was accepted")


def install(data, root, target, backend):
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        # package.verify already checked the exact member list and canonical metadata.
        z.extractall(root)
        for exe in package.INSTALL[target][:2]:
            (root / exe).chmod(0o755)
    # Load the ABI probe in an isolated child so a Windows DLL cannot remain mapped.
    probe = ("import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import package; "
             "package.check_library(Path(sys.argv[2]),sys.argv[3])")
    subprocess.run([sys.executable, "-I", "-B", "-c", probe, package.ROOT / "scripts",
                    root / package.INSTALL[target][2], backend], cwd=root, timeout=30, check=True)


def exercise(root, target, backend, *, hide_gpu=False):
    c, zig = package.INSTALL[target][:2]
    env = os.environ.copy()
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if target == "linux-x86_64":
        # Make the packaged library take precedence over a system installation.
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
            str(root / "lib"), env.get("LD_LIBRARY_PATH"))))

    def run(exe, *flags):
        return subprocess.run([root / exe, root / DEMO, *flags], cwd=root, env=env,
                              text=True, capture_output=True, timeout=60)

    checks = []
    if hide_gpu:
        failed = run(c, "--cuda")
        reason = "NoCudaDevice" if backend == "cuda" else "create"
        if (failed.returncode != 1 or failed.stdout.strip()
                or failed.stderr.strip() != f"zig-ml error 6 ({reason})"):
            raise ValueError("Expected CUDA unavailability and no output")
        checks.append("cuda_unavailable")
    elif backend == "cuda":
        result = run(c, "--cuda")
        if result.returncode or result.stdout.strip() != "Predictions: [7.5, -2.5]":
            raise ValueError("CUDA prediction failed")
        checks.append("c_cuda")
    for exe, expected, label in ((c, "[7.5, -2.5]", "c_cpu"), (zig, "{ 7.5, -2.5 }", "zig_cpu")):
        result = run(exe)
        if result.returncode or result.stdout.strip() != "Predictions: " + expected:
            raise ValueError(f"Prediction failed for {label}")
        checks.append(label)
    return checks


def drill(root, candidate, previous, candidate_version, previous_version, backend,
          allowed_signers, identity):
    if version_number(previous_version) >= version_number(candidate_version):
        raise ValueError("Rollback requires a lower major.minor.patch version")
    target = host_target()
    # Freeze the independently provided policy for all checks.
    signers = root / "policy"
    signers.write_bytes(package.read_file(allowed_signers))
    policy = dict(identity=identity, allowed_signers=signers)
    new, new_info = verify_archive(candidate, candidate_version, target, backend, policy)
    old, old_info = verify_archive(previous, previous_version, target, backend, policy)
    if new_info["demo_sha256"] != old_info["demo_sha256"]:
        raise ValueError("Expected identical demo fixtures")
    check_tamper(candidate, new, root / "tamper", policy)
    install(new, root / "candidate", target, backend)
    candidate_checks = exercise(root / "candidate", target, backend)
    fallback = exercise(root / "candidate", target, backend, hide_gpu=True)
    install(old, root / "previous", target, backend)
    restored = exercise(root / "previous", target, backend)
    return dict(target=target, backend=backend, candidate=new_info, previous=old_info,
                policy_sha256=package.sha256(signers.read_bytes()),
                identity_sha256=package.sha256(identity.encode()), tamper_rejected=True,
                candidate_checks=candidate_checks, disabled_checks=fallback,
                restored_checks=restored, passed=True)


def build(root, revision, zig_root, backend, key, out):
    """Build a trusted Git tree. v0.5 predates the packaging tool and notices."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=package.ROOT)

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    archive = git("archive", commit, "--", "build.zig", "build.zig.zon", ".zigversion",
                  "src", "include", "examples", "tests", "README.md")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(root, filter="data")
    version = re.search(r'\.version\s*=\s*"([^"]+)"', (root / "build.zig.zon").read_text())[1]
    version_number(version)
    (root / "docs").mkdir()
    (root / "scripts").mkdir()
    for name in ("docs/NOTICES.md", "scripts/package.py"):
        shutil.copyfile(package.ROOT / name, root / name)
    zig = zig_root / ("zig.exe" if os.name == "nt" else "zig")
    subprocess.run([zig, "build", "deploy", "-Doptimize=fast", "-Dcuda=" + str(backend == "cuda").lower(),
                    "-p", "install"], cwd=root, check=True)
    subprocess.run([sys.executable, "-I", "-B", "scripts/package.py", "create",
                    "--prefix", "install", "--backend", backend, "--zig-root", zig_root,
                    "--out", out, "--sign-key", key], cwd=root, check=True, stdout=subprocess.DEVNULL)
    return out / f"zig-ml-compiler-{version}-{host_target()}-{backend}.zip", version, commit


def rehearse(root, args):
    key = root / "disposable"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", TEST_ID, "-f", key],
                   check=True)
    out = root / "signed"
    out.mkdir()
    signers = out / "test-only-allowed-signers"
    signers.write_bytes(TEST_ID.encode() + b" " + key.with_suffix(".pub").read_bytes())
    zig = args.zig_root.resolve(strict=True)
    previous, old, baseline = build(root / "old", args.baseline, zig, args.backend, key, out)
    candidate, new, revision = build(root / "new", "HEAD", zig, args.backend, key, out)
    key.unlink()
    result = drill(root, candidate, previous, new, old, args.backend, signers, TEST_ID)
    result.update(signing="disposable_test_only", baseline_revision=baseline,
                  candidate_revision=revision)
    if args.retain_dir:
        args.retain_dir.mkdir()
        for path in (candidate, previous):
            for suffix in (".zip", ".zip.sha256", ".zip.sha256.sig"):
                item = path.with_suffix(suffix)
                shutil.copyfile(item, args.retain_dir / item.name)
        shutil.copyfile(signers, args.retain_dir / signers.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    local = commands.add_parser("rehearse", help="Build two trusted commits and sign with a test key")
    local.add_argument("--baseline", required=True)
    local.add_argument("--zig-root", type=Path, required=True)
    local.add_argument("--retain-dir", type=Path, help="New directory for signed test ZIPs and public policy")
    signed = commands.add_parser("verify", help="Check existing signed packages against an external policy")
    for flag in ("--candidate", "--previous", "--allowed-signers"):
        signed.add_argument(flag, type=Path, required=True)
    for flag in ("--candidate-version", "--previous-version", "--identity"):
        signed.add_argument(flag, required=True)
    for command in (local, signed):
        command.add_argument("report", type=Path, help="New JSON evidence file")
        command.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    if args.report.exists() or args.report.is_symlink():
        parser.error("Use a new report path")
    with tempfile.TemporaryDirectory() as tmp:
        if args.mode == "rehearse":
            result = rehearse(Path(tmp), args)
        else:
            result = drill(Path(tmp), args.candidate, args.previous, args.candidate_version,
                           args.previous_version, args.backend, args.allowed_signers, args.identity)
            result["signing"] = "disposable_test_only" if args.identity == TEST_ID else "external_policy"
    with args.report.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(result, indent=2), file=f)
    print("Verified signed packages, tamper rejection, CPU fallback and rollback", result["signing"])


if __name__ == "__main__":
    main()
