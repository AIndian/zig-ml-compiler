# Packaging and rollback

Use [the packaging tool](../scripts/package.py) for internal testing of native Windows x86-64 and Linux x86-64 builds. The package version comes from [build.zig.zon](../build.zig.zon), and the C interface stays at ABI 1. A development archive can be tested while qualification is in progress. A production release still needs a passing qualification record, approved signing identity, dependency review and an explicit release decision.

## Build the two packages

Use a clean checkout of the exact commit to test. Keep the commit ID with the verification record. Choose the official Zig version listed in [.zigversion](../.zigversion) and Python 3.13. Use fresh install and archive directories. Packaging reads the supplied install prefix, loads its native library to check the ABI and backend, and reads the header, notices and sample from the checkout. Use trusted build inputs. The ABI probe cannot establish which commit produced an existing binary.

Run these commands from the repository root in Windows PowerShell. Use the CPU commands alone on a CPU-only machine.

```powershell
$root = ".tools/zig-x86_64-windows-0.17.1"
& "$root/zig.exe" build deploy -Doptimize=fast -p zig-out/cpu
& "$root/zig.exe" build deploy -Doptimize=fast -Dcuda=true -p zig-out/gpu
py -3.13 -B scripts/package.py create --prefix zig-out/cpu --backend cpu --zig-root $root --out zig-out/packages
py -3.13 -B scripts/package.py create --prefix zig-out/gpu --backend cuda --zig-root $root --out zig-out/packages
py -3.13 -B -m unittest discover -s scripts -p test_package.py
```

For Linux, set `ZIG_ROOT` to the extracted Zig distribution. The Linux layout expects the glibc build.

```sh
"$ZIG_ROOT/zig" build deploy -Doptimize=fast -p zig-out/cpu
"$ZIG_ROOT/zig" build deploy -Doptimize=fast -Dcuda=true -p zig-out/gpu
python3 -B scripts/package.py create --prefix zig-out/cpu --backend cpu --zig-root "$ZIG_ROOT" --out zig-out/packages
python3 -B scripts/package.py create --prefix zig-out/gpu --backend cuda --zig-root "$ZIG_ROOT" --out zig-out/packages
python3 -B -m unittest discover -s scripts -p test_package.py
```

The archive contains `bin`, `include`, `lib`, both example sources, the two-layer demo ONNX file, [dependency notices](NOTICES.md), license texts from the Zig distribution and a manifest. The CUDA archive can also run CPU requests. See the [deployment guide](DEPLOY.md) for NVIDIA runtime requirements. Debug symbol files, toolchains, NVIDIA redistributables and unlisted files in the prefix are excluded.

`manifest.json` records the package format, project version, ABI, platform, backend, Zig version and SHA-256 of each payload file. The adjacent `.zip.sha256` file identifies the complete archive. A SHA-256 digest is a fingerprint of the bytes. Build artifacts, header, sources, notices and metadata must be identical for a byte-identical ZIP. File order, archive times and permissions are fixed, and members are stored without compression. Repeat packaging with a second `--out` directory and compare the two ZIP hashes. Fresh compilations may differ with paths, target CPU, compiler settings or toolchain. Keep builds for different CPUs separate.

## Check a local unsigned build

```powershell
$zip = "zig-out/packages/zig-ml-compiler-1.0.0-dev-windows-x86_64-cpu.zip"
py -3.13 -B scripts/package.py verify $zip --allow-unsigned
if ($LASTEXITCODE) { throw "Verification failed" }
Expand-Archive -LiteralPath $zip -DestinationPath zig-out/check-cpu
& ./zig-out/check-cpu/bin/infer.exe zig-out/check-cpu/tests/models/demo.onnx
& ./zig-out/check-cpu/bin/infer-zig.exe zig-out/check-cpu/tests/models/demo.onnx
```

Both callers must produce `7.5` and `-2.5`. Test the CUDA archive in a separate directory with `--cuda` on the C caller. On Linux, verify the corresponding `linux-x86_64` archive with `python3`, unpack with `unzip` into an empty directory, and run the examples without `.exe`.

Unsigned verification checks integrity, member names, permissions and manifest consistency. It cannot authenticate the publisher. Only use `--allow-unsigned` for trusted local development inputs. The verifier never extracts the package or loads the supplied library.

## Sign and verify a release candidate

An authorized release operator supplies an existing key explicitly. The optional [OpenSSH signing and verification commands](https://man.openbsd.org/ssh-keygen) sign the complete checksum line, including the archive filename, in the namespace `zig-ml-compiler-release`. The detached signature is stored as `.zip.sha256.sig`. The ZIP itself is identical for signed and unsigned packages built from identical inputs. Keep the ZIP and both sidecars together and keep their filenames unchanged.

```powershell
py -3.13 -B scripts/package.py create --prefix zig-out/cpu --backend cpu --zig-root $root --out zig-out/signed --sign-key $releaseKey
if ($LASTEXITCODE) { throw "Signing failed" }
$zip = "zig-out/signed/zig-ml-compiler-1.0.0-dev-windows-x86_64-cpu.zip"
py -3.13 -B scripts/package.py verify $zip --allowed-signers $trustedSigners --identity $releaseIdentity
if ($LASTEXITCODE) { throw "Verification failed" }
```

Set `$releaseKey` to an authorized local signing key file. The private key stays outside the project and deployment prefix. Set `$trustedSigners` to a separately provisioned OpenSSH allowed-signers file and `$releaseIdentity` to the expected signer principal. Obtain both from the deployment policy independently of the archive. Verification requires a signature by default. A missing or rejected signature blocks installation. The [unit tests](../scripts/test_package.py) mock OpenSSH to exercise signing policy without using credentials. A release operator must test the actual signature with the trusted identity before publication.

## Disable CUDA and roll back

1. Keep the last verified package, its sidecars, compatible model files and deployment settings in a separate version directory. Record the exact target CPU, operating system, ABI and GPU driver used to qualify it.
2. On an execution failure, stop sending new calls to the affected worker. Treat the failed result as unusable. Drain healthy outstanding calls and destroy the handles. If the worker cannot recover, replace the process.
3. To disable CUDA, create new handles with `ZML_CPU` or launch the verified CPU package. Rerun the demo and an application-specific validation batch before accepting traffic. Record the backend change and the failed status. Avoid logging input data or weights.
4. For a full rollback, verify the previous package and signature against the separately provisioned signer policy. Unpack to a clean, separate directory and restart the worker with that directory’s binaries, libraries and matching model files. Avoid replacing a mapped library in place.
5. Confirm `zml_abi_version()`, run both example callers and repeat a representative application request. Compare the result, memory high-water mark and latency with the previous qualification record. Resume traffic only when these checks pass. Keep the failed version isolated for investigation.
