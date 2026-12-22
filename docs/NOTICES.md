# Runtime and dependency notices

This is an internal development build of zig-ml-compiler. These notices cover third-party components. No separate license for the project's own code is specified here.

## Packaged components

The packaging script copies the license files from the pinned Zig distribution, preserving the original texts. The archive includes the notices for its target platform.

| Component | Use | Notice inside the archive |
| --- | --- | --- |
| Zig standard library and runtime | Compiled into the Zig programs and library | `licenses/zig.txt` from `LICENSE` in the Zig distribution |
| MinGW-w64 (Windows) | C runtime support supplied with Zig for the Windows GNU target | `licenses/mingw-w64.txt` from `lib/libc/mingw/COPYING` |
| GNU C Library (Linux) | C runtime support for the Linux GNU target | `licenses/glibc.txt` from `lib/libc/glibc/LICENSES` |

Sources and upstream terms are available from the [Zig project](https://ziglang.org/download/), [MinGW-w64 project](https://github.com/mingw-w64/mingw-w64/blob/master/COPYING) and [GNU C Library project](https://www.gnu.org/software/libc/). The Linux runtime uses the system's glibc. Use the published license and corresponding source information from the operating system distributor for that installed library.

## External components

- CUDA-enabled builds load NVIDIA's driver, CUDA Runtime and cuBLASLt from the host. The package includes no NVIDIA libraries or installers. See [NVIDIA CUDA Toolkit terms](https://docs.nvidia.com/cuda/eula/index.html).
- The included demo model is generated from project-defined constants. The importer is written in Zig. ONNX, ONNX Runtime, Python, NumPy and protobuf are used outside this package for development and independent validation.
- OxCaml and OpenBLAS are external benchmark tools. OpenSSH is an optional build and verification tool. Their executables and libraries are excluded from the archive.

Before public distribution, review the project license, target-specific linked components, any required source materials and the actual build's notices.
