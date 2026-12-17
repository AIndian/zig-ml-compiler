# Running Zig ML graphs on NVIDIA GPUs

[Quick start](../README.md#run-the-same-model-on-nvidia-cuda) · [Code walkthrough](WALKTHROUGH.md) · [Measured results](../benchmarks/V03.md)

Use the CPU for the default build. Pass `-Dcuda=true` to expose `ml.cuda` and the GPU commands. Both backends take a verified schedule from `ml.compile`, `ml.compileGraph` or `ml.GraphPlan(capacity).init`. The CUDA preparation step picks algorithms, uploads the parameters and makes a GPU model. No code in this version automatically picks a device for you.

## Setup and checks

Use Zig 0.17.1 and 64-bit Windows or Linux. The GPU path needs an NVIDIA device with compute capability 7.5 or newer, a CUDA 13 compatible driver, CUDA runtime and cuBLASLt. The support boundary we have actually tested is an RTX 5090 on Windows and Ubuntu under WSL2. Other devices must also have suitable FP32 algorithms.

| System | Where the loader looks |
| --- | --- |
| Windows | `nvcuda.dll` in System32 and `cudart64_13.dll` and `cublasLt64_13.dll` under `CUDA_PATH\bin\x64` or `CUDA_PATH\bin`. Point `CUDA_PATH` to the toolkit root. |
| Linux | `libcuda.so.1`, `libcudart.so.13` and `libcublasLt.so.13` through the dynamic loader. Set `LD_LIBRARY_PATH` for nonstandard locations. Only the CUDA-enabled build links libc for loading libraries. |

```sh
zig build test
zig build cuda-check -Dcuda=true
zig build test -Dcuda=true --summary all
zig build test -Dcuda=true -Doptimize=fast --summary all
zig build cuda-run -Dcuda=true
zig build cuda-bench -Dcuda=true -Doptimize=fast
```

The CPU suite has 19 tests. `cuda-check` compiles the GPU programs and tests without running them, so ordinary CI hosts need no toolkit or GPU. The two `test -Dcuda=true` commands also run nine hardware tests. Use `cuda-test` for just those tests. To run NVIDIA's device memory checker, make `compute-sanitizer` available on your path, then run the following commands. On Windows the installed executable ends in `.exe`.

```sh
zig build cuda-test-bin -Dcuda=true
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 77 ./zig-out/bin/cuda-tests
```

## What the GPU runs

A model with `M` inputs of width `K` and `N` output features stores its numbers in rows. The [matrix multiplication code](../src/cuda/gemm.zig) views those bytes as columns in reverse order of operands. This computes `Yᵀ = Wᵀ Xᵀ` with dimensions `[N,K] × [K,M]`. No transpose copy is necessary. Each of the `N` rows of this view gets the bias for one original output column.

[cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul) is NVIDIA's configurable matrix multiplication library. An **epilogue** applies bias, ReLU or both as the product is written. The compiler requests full FP32 computation with `CUBLAS_COMPUTE_32F_PEDANTIC`. It describes the alignment of each subrange, asks the library for up to eight algorithm candidates and keeps the first successful choice within the workspace limit. This is a heuristic selection. The implementation does no timed tuning.

When the library cannot prepare the fused operation, Zig requests a plain product and launches the [pointwise kernel](../src/cuda/pointwise.ptx) on the same stream. This small PTX program also handles standalone bias, ReLU and residual addition. PTX is NVIDIA's virtual instruction set. The driver translates it on demand. Each thread handles one element, with a bounds check for the last block. A period of zero skips addition, a column count repeats the bias, and a full tensor length adds another tensor. Use `.{ .fuse = false }` in `cuda.prepare` to force separate processing of a product's epilogue. A missing plain algorithm or execution failure returns an error.

## Ownership and timing

See the [working demo](../src/cuda_demo.zig) and the [README example](../README.md#run-the-same-model-on-nvidia-cuda). Keep the API, model and requests at stable addresses. Release them in reverse order with `defer`. Treat each as a single owner and avoid copying live handles. Use the same current device throughout their lifetimes.

| Owner | Responsibility |
| --- | --- |
| [Api](../src/cuda/abi.zig) | Resolves the CUDA Runtime, Driver and cuBLASLt C functions. Windows keeps the runtime DLL mapped through process exit. Unloading and reloading it between tests caused cuBLASLt status 14 on this driver. Each explicit library open still has a matching close. |
| [Prepared model](../src/cuda.zig) | Owns a schedule snapshot, immutable GPU weights, matrix descriptors, algorithms, the library handle and optional PTX module. After preparation the original host parameter array can be released. To change weights, prepare a new model. |
| [Request](../src/cuda/request.zig) | Owns a non-blocking stream, two timing events, GPU input, output, scratch and library workspace. Each stream runs one step at a time, so workspace equals the largest selected requirement. The default limit is 8 MiB per request. Set `workspace_limit` in bytes during preparation. |
| [Diagnostic](../src/cuda/context.zig) | Caller-owned record with device number, operation, schedule step, shape, status domain and code. Keep it alive for the request and use a different record for each concurrent request. |

`request.run(input, output)` uploads the inputs, executes the graph, copies the outputs back and waits for completion. A stream queues operations in order. An event marks a point in that queue. The following sequence reuses the uploaded input for three calls.

```zig
try request.upload(&x);
try request.begin();
for (0..3) |_| try request.enqueue();
try request.finish();
const group_ns = try request.elapsedNs();
try request.download(&y);
```

The event interval measures a group on one stream. Measure wall time from before `begin` through `finish` for caller-visible time. Divide a grouped interval by the number of calls only when reporting a throughput average. The last result overwrites earlier ones. For distinct host results inside one group, use `enqueueHost` with separate output buffers. Retain all borrowed buffers until `finish` returns. Pageable host memory can block the submitting thread.

For GPU data owned by another library, use `enqueueDevice(input, output)` between `begin` and `finish`. Each `ml.cuda.DeviceBuffer` carries a device pointer and a length in floats. Supply disjoint, 256-byte-aligned allocations on this device, separate from the model and request storage. Establish input readiness before submission. Read the caller-owned output after completion. `download` is reserved for the request's own output. This version still allocates the request's internal input and output buffers even in external-buffer mode.

If execution fails, the request drains its stream and enters a failed state. Destroy it before retrying. Successful calls reuse the buffers. Two requests can submit work against one prepared model using distinct streams. The [integration tests](../tests/cuda.zig) complete them in reverse order. Actual hardware overlap depends on scheduling and transfer behavior.

## Limits and troubleshooting

- `ml.GraphPlan.init` is the CPU schedule builder. Its legacy `.device = .cuda` option still returns `UnsupportedDevice`. Build a normal plan, then call `ml.cuda.prepare` to bind it to the GPU. This separates CPU calls from device resource ownership.
- The input, weights and outputs are two-dimensional, row-major FP32 tensors. Matrix dimensions must fit a positive signed 32-bit integer. Each scheduled result is limited to 2³² − 1 elements. The CPU shape and buffer checks still apply.
- A missing driver, runtime, library or symbol fails at `Api.open`. A missing device fails at preparation. Inspect the Zig error and diagnostic for unsupported shapes, algorithm selection, allocation or launch failures. Asynchronous failures may surface at a later synchronization.
- The [Zig benchmark](../src/cuda_bench.zig) emits JSON with event and wall timings. The [collector](../benchmarks/cuda_collect.py) checks sample counts, order and checksums. The [trace extractor](../benchmarks/trace.py) checks the two-layer Nsight export. The [report](../benchmarks/V03.md) includes commands and raw results.
