"""Build and verify local deployment archives. See docs/PACKAGING.md."""
import argparse
import ctypes as ct
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "zig-ml-compiler-release"
ABI = 1
MAX_BYTES = 256 * 1024 * 1024
VERSION = r"\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?"
COMMON = ("include/zig_ml.h", "examples/infer.c", "examples/infer.zig",
          "tests/models/demo.onnx", "NOTICES.md", "licenses/zig.txt")
INSTALL = {
    "windows-x86_64": ("bin/infer.exe", "bin/infer-zig.exe", "bin/zig_ml.dll", "lib/zig_ml.lib"),
    "linux-x86_64": ("bin/infer", "bin/infer-zig", "lib/libzig_ml.so"),
}
RUNTIME_LICENSE = {
    "windows-x86_64": ("licenses/mingw-w64.txt", "lib/libc/mingw/COPYING"),
    "linux-x86_64": ("licenses/glibc.txt", "lib/libc/glibc/LICENSES"),
}


def read_file(path):
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError(f"Missing, empty, linked or oversized package input: {path}")
    return path.read_bytes()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def manifest(files, target, backend, version, zig):
    values = dict(format=1, abi=ABI, version=version, zig=zig, target=target, backend=backend,
                  sha256={k: sha256(v) for k, v in files.items()})
    return (json.dumps(values, indent=2, sort_keys=True) + "\n").encode()


def zip_bytes(files):
    # Fixed metadata and uncompressed entries make this independent of mtimes,
    # umask, current platform and the zlib version.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            mode = 0o755 if name.startswith("bin/") else 0o644
            entry.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(entry, data)
    return buffer.getvalue()


def check_library(path, backend):
    # Called only during creation from a trusted native build. ABI v1 defers
    # loading the driver to prepare, so a CUDA installation isn't needed here.
    lib = ct.CDLL(str(path.resolve()))
    lib.zml_abi_version.restype = ct.c_uint32
    if lib.zml_abi_version() != ABI:
        raise ValueError("Incompatible C ABI")
    lib.zml_create.argtypes = (ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_void_p))
    lib.zml_create.restype = ct.c_uint32
    lib.zml_destroy.argtypes = (ct.c_void_p,)
    lib.zml_destroy.restype = None
    handle = ct.c_void_p()
    result = lib.zml_create(ABI, 1, ct.byref(handle))
    if handle:
        lib.zml_destroy(handle)
    if result != (0 if backend == "cuda" else 6):
        raise ValueError(f"Backend mismatch or failed ABI probe for {backend} (status {result})")


def create(prefix, backend, zig_root, out, sign_key=None):
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise ValueError("Only native x86_64 builds are supported")
    target = platform.system().lower() + "-x86_64"
    if target not in INSTALL:
        raise ValueError("Only Windows and Linux are supported")
    metadata = (ROOT / "build.zig.zon").read_text(encoding="utf-8")
    match = re.search(r'\.version\s*=\s*"(' + VERSION + ')"', metadata)
    if not match:
        raise ValueError("Missing project version")
    version = match[1]
    zig = (ROOT / ".zigversion").read_text().strip()
    compiler = zig_root / ("zig.exe" if target.startswith("windows") else "zig")
    if subprocess.check_output([compiler.resolve(), "version"], text=True).strip() != zig:
        raise ValueError("Zig version does not match .zigversion")

    files = {name: read_file(prefix / name) for name in (*INSTALL[target], "include/zig_ml.h")}
    if files["include/zig_ml.h"] != read_file(ROOT / "include/zig_ml.h"):
        raise ValueError("Installed header differs from the checkout")
    check_library(prefix / INSTALL[target][2], backend)
    for name in ("examples/infer.c", "examples/infer.zig", "tests/models/demo.onnx"):
        files[name] = read_file(ROOT / name)
    files["NOTICES.md"] = read_file(ROOT / "docs/NOTICES.md")
    files["licenses/zig.txt"] = read_file(zig_root / "LICENSE")
    notice, source = RUNTIME_LICENSE[target]
    files[notice] = read_file(zig_root / source)
    files["manifest.json"] = manifest(files, target, backend, version, zig)
    data = zip_bytes(files)
    if len(data) > MAX_BYTES:
        raise ValueError("Package too large")

    out.mkdir(parents=True, exist_ok=True)
    package = out / f"zig-ml-compiler-{version}-{target}-{backend}.zip"
    checksum = package.with_suffix(".zip.sha256")
    signature = checksum.with_suffix(".sha256.sig")
    if any(path.exists() or path.is_symlink() for path in (package, checksum, signature)):
        raise FileExistsError(f"Use a fresh output folder for {package.name}")
    line = f"{sha256(data)}  {package.name}\n".encode("ascii")
    outputs = [(package, data), (checksum, line)]
    if sign_key:
        sig = subprocess.check_output(
            ["ssh-keygen", "-Y", "sign", "-f", sign_key.resolve(), "-n", NAMESPACE, "-"], input=line)
        if not sig.startswith(b"-----BEGIN SSH SIGNATURE-----"):
            raise ValueError("Signing produced no SSH signature")
        outputs.append((signature, sig))
    for path, value in outputs:
        with path.open("xb") as stream:
            stream.write(value)
    return package


def verify(package, *, allow_unsigned=False, allowed_signers=None, identity=None):
    # Never load or extract untrusted package contents.
    checksum = package.with_suffix(".zip.sha256")
    signature = checksum.with_suffix(".sha256.sig")
    line = read_file(checksum)
    data = read_file(package)
    if line != f"{sha256(data)}  {package.name}\n".encode("ascii"):
        raise ValueError("Archive checksum or filename mismatch")
    if allow_unsigned:
        if identity or allowed_signers or signature.exists() or signature.is_symlink():
            raise ValueError("Supply --allowed-signers and --identity for signed packages")
    else:
        if not (allowed_signers and identity and signature.is_file()):
            raise ValueError("Signature, allowed signers file and signer identity required")
        subprocess.run(["ssh-keygen", "-Y", "verify", "-f", allowed_signers.resolve(),
                        "-I", identity, "-n", NAMESPACE, "-s", signature.resolve()],
                       input=line, check=True)

    pattern = rf"zig-ml-compiler-({VERSION})-(windows-x86_64|linux-x86_64)-(cpu|cuda)\.zip"
    match = re.fullmatch(pattern, package.name)
    if not match:
        raise ValueError("Unexpected package name")
    version, target, backend = match.groups()
    names = set(COMMON) | set(INSTALL[target]) | {RUNTIME_LICENSE[target][0], "manifest.json"}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("Unexpected, duplicate or missing archive entry")
        if any(entry.compress_type != zipfile.ZIP_STORED or not 0 < entry.file_size <= MAX_BYTES
               for entry in archive.infolist()):
            raise ValueError("Invalid archive entry")
        files = {name: archive.read(name) for name in names}
    raw = files.pop("manifest.json")
    meta = json.loads(raw)
    if not isinstance(meta, dict) or not re.fullmatch(VERSION, str(meta.get("zig"))):
        raise ValueError("Missing toolchain version")
    if raw != manifest(files, target, backend, version, meta["zig"]):
        raise ValueError("Manifest mismatch")
    files["manifest.json"] = raw
    if zip_bytes(files) != data:
        raise ValueError("Archive metadata or file permissions mismatch")
    return sha256(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("create")
    pack.add_argument("--prefix", type=Path, required=True)
    pack.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    pack.add_argument("--zig-root", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--sign-key", type=Path, help="Explicit OpenSSH release signing key")
    audit = commands.add_parser("verify")
    audit.add_argument("package", type=Path)
    audit.add_argument("--allow-unsigned", action="store_true", help="Local integrity checks only")
    audit.add_argument("--identity", help="Expected release signer")
    audit.add_argument("--allowed-signers", type=Path, help="Trusted OpenSSH allowed signers file")
    args = parser.parse_args()
    try:
        if args.command == "create":
            path = create(args.prefix, args.backend, args.zig_root, args.out, args.sign_key)
            print("Signed" if args.sign_key else "Unsigned", path)
        else:
            digest = verify(args.package, allow_unsigned=args.allow_unsigned,
                            allowed_signers=args.allowed_signers, identity=args.identity)
            print("Unsigned integrity check" if args.allow_unsigned else "Verified signature and integrity",
                  digest, args.package)
    except (ValueError, OSError, AttributeError, subprocess.CalledProcessError, zipfile.BadZipFile) as err:
        sys.exit(f"Package verification or creation failed: {err}")


if __name__ == "__main__":
    main()
