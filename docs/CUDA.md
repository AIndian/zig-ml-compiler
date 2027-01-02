# Running Zig ML graphs on NVIDIA GPUs

[Quick start](../README.md#run-the-same-model-on-nvidia-cuda) · [Code walkthrough](WALKTHROUGH.md) · [Performance matrix](../benchmarks/MATRIX.md) · [Qualification checks](QUALIFICATION.md) · [Context loss](RECOVERY.md)

Use the CPU for the default build. Pass `-Dcuda=true` to expose `ml.cuda` and the GPU commands. Both backends take a verified schedule from `ml.compile`, `ml.compileGraph` or `ml.GraphPlan(capacity).init`. The CUDA preparation step picks algorithms, uploads the parameters and makes a GPU model. Fixed models can also opt into [measured selection](#choosing-a-device).

## Setup and checks

Use Zig 0.17.1 and 64-bit Windows or Linux. The GPU path needs an NVIDIA device with compute capability 7.5 or newer, a CUDA 13 compatible driver, CUDA runtime and cuBLASLt. The support boundary we have actually tested is an RTX 5090 on Windows and Ubuntu under WSL2. Other devices must also have suitable FP32 algorithms.

| System | Where the loader looks |
| --- | --- |
| Windows | `nvcuda.dll` in System32 and `cudart64_13.dll` and `cublasLt64_13.dll` under `CUDA_PATH\bin\x64` or `CUDA_PATH\bin`. Point `CUDA_PATH` to the toolkit root. |
| Linux | `libcuda.so.1`, `libcudart.so.13` and `libcublasLt.so.13` through the dynamic loader. Set `LD_LIBRARY_PATH` for nonstandard locations. The CUDA loader uses libc. The C ABI and example caller also link libc in CPU-only installs. |

```sh
zig build test
zig build cuda-check -Dcuda=true
zig build test -Dcuda=true --summary all
zig build test -Dcuda=true -Doptimize=fast --summary all
zig build cuda-run -Dcuda=true
zig build cuda-bench -Dcuda=true -Doptimize=fast
```

The CPU-only build runs 39 tests, including ONNX and C interface checks. `cuda-check` compiles the GPU programs and tests without running them, so ordinary CI hosts need no toolkit or GPU. Each `test -Dcuda=true` command runs 100 tests. The importer and C interface also execute GPU checks in this configuration. The dedicated CUDA suite accounts for 61 of the tests. Use `cuda-test` for just those tests. To run NVIDIA's device memory checker, make `compute-sanitizer` available on your path, then run the following commands. On Windows the installed executable ends in `.exe`.

```sh
zig build cuda-test-bin -Dcuda=true
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 77 ./zig-out/bin/cuda-tests
```

## Loading ONNX models

See the [deployment guide](DEPLOY.md) for the C and Zig examples. In Zig, pass `model.plan` and `model.params` from `ml.onnx.load` to `ml.cuda.prepare`. C ABI v1 supports explicit FP32 host requests. For resident buffers or graph replay use the Zig API.

## What the GPU runs

A model with `M` inputs of width `K` and `N` output features stores its numbers in rows. The [matrix multiplication code](../src/cuda/gemm.zig) views those bytes as columns in reverse order of operands. This computes `Yᵀ = Wᵀ Xᵀ` with dimensions `[N,K] × [K,M]`. No transpose copy is necessary. Each of the `N` rows of this view gets the bias for one original output column.

[cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul) is NVIDIA's configurable matrix multiplication library. An **epilogue** applies bias, ReLU or both as the product is written. For general FP32 products the compiler requests full FP32 computation with `CUBLAS_COMPUTE_32F_PEDANTIC`. It describes the alignment of each subrange, asks the library for up to eight algorithm candidates and keeps the first successful choice within the workspace limit. A heuristic is the library’s estimate of which algorithm will work well. To measure the alternatives during preparation, enable [tuning](#tuning-and-precision).

When the library cannot prepare the fused operation, Zig requests a plain product and launches the [pointwise kernel](../src/cuda/pointwise.ptx) on the same stream. This small PTX program also handles standalone bias, ReLU and residual addition. PTX is NVIDIA's virtual instruction set. The driver translates it on demand. Each thread handles one element, with a bounds check for the last block. A period of zero skips addition, a column count repeats the bias, and a full tensor length adds another tensor. Use `.{ .fuse = false }` in `cuda.prepare` to force separate processing of a product's epilogue. A missing plain algorithm or execution failure returns an error.

### Small 128-wide dense layers

By default, [preparation](../src/cuda.zig) selects a [specialized kernel](../src/cuda/dense128.ptx) for one FP32 product with 1–256 input rows, 128 input features and 128 output columns. It requires unit scale, fused bias and ReLU, and no exported copy of the input. Tuning, FP16, unfused operations, other shapes and more complex graphs retain the library path. Use `.{ .dense128 = false }` in `cuda.prepare` or `Auto.init` to compare against cuBLASLt.

Preparation reorders a temporary copy of the weights and leaves the bias at its original offset. This costs 66,048 temporary host bytes, released after upload. Device storage remains 66,048 bytes for weights and bias, with zero product workspace. Input and output remain row-major. Each **warp**, a group of 32 CUDA threads, computes four output columns for one row. Eight threads share each dot product. Each thread reads four vectors of four values and uses FP32 fused multiply-add. Three exchanges between threads sum the eight partial results before the kernel adds bias and applies ReLU. Only the four threads that store output load bias and, when present, the shortcut. All 32 threads still participate in the exchanges.

For a residual block with up to 64 rows the kernel can compute `ReLU(XW + b) + X` in the same launch. It reads the original input before accumulating the product, then adds the shortcut after ReLU. Both operand orders of the final add work. Only the sum may be exported. A second activation or a request to return the intermediate needs the general path. The fused request skips `4 × rows × 128` bytes of scratch storage. `Auto` still checks its device budget using the full plan scratch size so that fallback fits. Use `.{ .residual128 = false }` to disable only residual fusion in explicit or automatic preparation.

This summation order can change rounding. The [integration tests](../tests/dense128.zig) compare every output against a double-precision reference with absolute tolerance `1e-5` plus relative tolerance `1e-4` on bounded inputs. Check accuracy on your model, especially for cancellation. Neither execution path changes the public input or parameter format.

`model.usesDense128()` identifies either packed variant. `model.usesResidual128()` identifies the fused shortcut. The specialized path has no cuBLASLt algorithm ID and reports `-1`. If the driver cannot compile PTX, preparation can fall back to cuBLASLt before packing. Invalid kernels and launch errors propagate. `runner.decision.dense128` identifies the GPU candidate measured by the selector, including when CPU wins. A cached GPU decision is invalidated if its kernel becomes unavailable.

### Tiny fused layers

Set `.{ .tiny = true }` at preparation to try the [single-block FP32 kernel](../src/cuda/tiny.ptx). A chain with one fused `ReLU(XW + b)` product, unit scale, M ≤ 32 and K and N ≤ 16 fits in one block of up to 512 threads. Each thread writes one output. Groups of four feature loads overlap while the multiply-adds remain in K order. Predicates guard the final one to three features. Bias follows the row-major weights, so there is no repacking or product workspace.

Check `model.usesTiny()` for the actual path. The default is off. Extra outputs, other graph operations, tuning, FP16, disabled fusion or unavailable PTX compilation leave the library path in place. Unexpected driver errors propagate. The [tests](../tests/tiny.zig) change inputs across ordinary, replayed and timed calls and compare every result to an FP32 reference.

### Scaled products

ONNX Gemm can scale the product by `alpha`. If `alpha` differs from one, the GPU computes an unscaled matrix product, then the pointwise kernel multiplies the completed sum by `alpha` before adding bias and applying ReLU. This order preserves cancellation in the [regression test](../tests/onnx.zig). The importer applies `beta` to the constant bias once. Ordinary unit-scale products retain the fused path.

## Ownership and timing

See the [working demo](../src/cuda_demo.zig) and the [README example](../README.md#run-the-same-model-on-nvidia-cuda). Keep the API, model and requests at stable addresses. Release them in reverse order with `defer`. Treat each as a single owner and avoid copying live handles. Use the same current device throughout their lifetimes.

| Owner | Responsibility |
| --- | --- |
| [Api](../src/cuda/abi.zig) | Resolves the CUDA Runtime, Driver and cuBLASLt C functions. Windows keeps the runtime DLL mapped through process exit. Unloading and reloading it between tests caused cuBLASLt status 14 on this driver. Each explicit library open still has a matching close. |
| [Prepared model](../src/cuda.zig) | Owns a schedule snapshot, immutable GPU weights, matrix descriptors, algorithms, the library handle and optional PTX module. After preparation the original host parameter array can be released. To change weights, prepare a new model. |
| [Request](../src/cuda/request.zig) | Owns a non-blocking stream, two timing events, GPU input, output, scratch and library workspace. Each stream runs one step at a time, so workspace equals the largest selected requirement. The default limit is 8 MiB per request. Set `workspace_limit` in bytes during preparation. |
| [Diagnostic](../src/cuda/context.zig) | Caller-owned record with device number, operation, schedule step, shape, status domain and code. Keep it alive for the request and use a different record for each concurrent request. |

`request.run(input, output)` uploads the inputs, executes the graph, copies the outputs back and waits for completion. A stream queues operations in order. An event marks a point in that queue. Use `request.run` to record the events needed by `elapsedNs`.

`request.runSync(input, output)` performs the same work and waits for its own stream without recording events. Automatic selection uses this path for direct and conventional staged copies. Automatic selection also defaults to a private stream wait for staged copy kernels. An accepted synchronous request invalidates prior timing data, so `elapsedNs` returns `error.NotCompleted` until the next successful timed request. Errors drain the stream and prevent request reuse. The following timed sequence reuses the uploaded input for three calls.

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

## Choosing a device

For a fixed FP32 model with host data, [Auto](../src/cuda/auto.zig) runs the whole graph on one device. The following code uses the [residual example](../README.md#compile-a-residual-graph) inside a function with `init: std.process.Init`. Keep the runner at a stable address and keep `params` immutable. Its references remain live until `deinit`. Give each concurrent caller a separate runner.

```zig
var api = try ml.cuda.Api.open();
defer api.close();
const Auto = ml.cuda.Auto(Residual);
var cache: Auto.Cache = .{};
var runner: Auto = .{};
defer runner.deinit();
try runner.init(init.io, &api, &params, &x, &cache, .{});
try runner.run(&x, &scratch, &y);
```

- **Calibration** compares CPU, direct CUDA and, when the host buffers fit, staged CUDA. Three passes rotate the paths. Each path runs six warmups and nine measured calls per pass. That costs 45 initial calls per path on a cache miss and yields 27 timings per path. After each pass the selector checks the last output of each GPU path against the CPU. All values must be finite and agree within absolute tolerance `1e-5` plus relative tolerance `1e-4`. A mismatch selects CPU without caching the result.
- **Confirmation** estimates sustained latency. The fastest path and any others within 50% of its initial median split a shared `confirmation_ns` allowance (default 50 ms). If any paths start outside that range, the selector reserves one eighth of the allowance to recheck them. A path runs extra calls only if 27 at its initial median would fit its share. It stops at 2,047 total timed calls or when the share expires. The clock is checked after each call, so each timing window can overrun by one prediction. Setup, initial passes and validation cost extra. Set `.{ .confirmation_ns = 0 }` to skip confirmation when startup time dominates.
- **Paired transfer measurements** apply when both GPU routes are contenders, copy kernels are active and each route can fit three windows of 27 pilot calls in its share. The selector alternates staged and direct three times. It takes a median over the last 127 calls or fewer in each window and uses the middle of those three medians. Each window is limited to 673 calls for a maximum of 2,046 measurements per path including the pilot. Timing is checked between calls, so a GPU path can overrun by one call per window, up to three calls in total. `decision.paired_transfers` records this choice. A single slow window has less influence on the cached transfer route.
- **Estimates** use the median of the latest 127 samples or all samples when fewer are available, choosing the upper middle value for an even count. If an excluded path would now win or tie, the selector can remeasure it within its share of the reserve. It uses up to 127 fresh samples for that estimate and retains the pilot timing separately. The selector verifies outputs after both rounds. The decision preserves each initial median in `initial_cpu_ns`, `initial_direct_ns` and `initial_staged_ns`, along with total counts in `cpu_samples`, `direct_samples` and `staged_samples`. An unavailable staging path has null medians and zero samples.
- **Selection** compares median host-to-host times. Direct transfers win a tie with staged transfers. CUDA must beat CPU. Inspect `runner.decision.direct_ns` and the optional `staged_ns` for the transfer measurements. The faster GPU time becomes `cuda_ns`. The decision also reports `cpu_ns`, `device`, `reason` and `cache_hit`. The [latency trials](../benchmarks/GPU_TAILS.md) use different data for calibration and timing.
- **Reuse** the initialized runner for subsequent inputs. The caller-owned cache remembers one measured choice per instance. The type fixes the graph and shape. The key includes device ordinal, compute capability, driver, runtime and cuBLASLt versions, graph, external event and mapping availability, transfer policy, the dense128 and residual128 options, the compact weight policy and actual layout eligibility, the confirmation budget and all four memory limits. A GPU cache hit still prepares weights and a request. Use `cache.clear()` when load, weights or deployment conditions change. No cache is written to disk. For a tuned CUDA choice, the cache also stores the cuBLASLt algorithm and fusion status. Each GPU cache hit checks the algorithm against the new descriptors and the original workspace requirement. A failed check invalidates the cache and selects CPU.
- **Graph replay** defaults to enabled in `Auto` when the optional CUDA Graph functions are present. Both calibration and execution use the same replay policy. `runner.decision.replay` reports the GPU candidate's policy even when CPU wins. A GPU cache hit creates a new request and graph for that runner's addresses. Pass `.{ .replay = false }` to use ordinary dispatch. If the driver lacks graph functions, automatic inference can still compare CPU and conventional CUDA. A graph setup error selects CPU for that initialization. Check `runner.cause` before trusting a timing.
- **CPU weight packing** puts all rows of a group of neighboring weight columns next to each other in memory. The [packed kernel](../src/cpu_panels.zig) supports a single fixed matrix product, including fused scale, bias and ReLU. It requires complete tiles. Ordinary FP32 packing needs more than one panel. Compact storage can also save bandwidth on a single panel. Other shapes, multiple steps and graphs exporting the input use the original kernel. The selector verifies exact equality with the original CPU output on the calibration input. A mismatch releases the panels and selects the original CPU path without caching.
- **Lossless storage** defaults to enabled on x86-64 targets with AVX-512F and 16 FP32 lanes. For a matrix of at least 64 KiB with a multiple of 16 input features, every weight must be signed zero or exactly representable as a normal binary16 number. The test checks the exponent and the low 13 fraction bits. An ineligible matrix uses ordinary FP32 packing if possible, otherwise the original layout. Biases and scales stay in FP32. Set `compact_weights = false` to opt out.
- **Rounding** depends on the current input. The kernel widens compact weights to FP32 and checks every new input for the same exact representation. When both operands qualify, their product needs at most 22 significant bits and fits the FP32 exponent range. A fused multiply-add then gives the same result as separate operations. Otherwise the kernel rounds each multiply and add separately in FP32. Both paths accumulate in the original feature order. Calibrate on representative inputs because the paths can have different costs.
- **CPU memory** is bounded by `ml.cuda.AutoOptions.cpu_pack_limit`, which defaults to 1 MiB. Each packed matrix uses `2 × K × N` bytes when `runner.decision.cpu_compact` is true and `4 × K × N` bytes otherwise, separate from biases and CUDA staging. Set the limit to zero to disable packing. `runner.decision.cpu_packed_bytes` reports the amount used for calibration. Only a selected CPU runner retains this copy until `deinit`. A CPU cache hit rebuilds the panels using the current weights. A GPU cache hit skips this allocation. Use `initWithAllocator` with a final allocator argument to track persistent CPU panels. The allocator must remain valid until teardown.
- **Fallback** is CPU on a cache miss with a null sample, an unavailable GPU, insufficient memory or a failed numerical check. To support a missing CUDA installation, handle `Api.open` errors in the caller and pass `null` instead of `&api`. Inspect `runner.cause` and `runner.diagnostic` for setup failures. GPU execution errors propagate once inference starts.
- **Staged transfers** use one reusable page-locked allocation when both FP32 buffers together fit `pinned_limit`, which defaults to 4 MiB per runner (previously 1 MiB). The runner copies each input into that memory, waits for the GPU to finish, then copies the output back. Both copies count toward measured latency. A failed completion leaves the staged result private. This allocation has no effect on which CPUs the operating system can schedule.
- **Sizing** uses `4 × (input_len + output_len)` bytes. Pass `.{ .pinned_limit = 0 }` to `init` to use the caller’s buffers directly. Larger requests also transfer directly. `runner.decision.pinned_bytes` reports the bytes used in calibration. CPU and direct CUDA selections release the allocation immediately and skip it on a cache hit. A staged CUDA runner retains it until `deinit`. A failed pin during setup selects CPU for that initialization and preserves an existing matching cache entry for retry.
- **Copy kernels** are enabled by default for staging at 8 KiB or more when graph replay and host mapping are available. They move data between the pinned buffers and the request’s device buffers. The selector still measures a direct transfer candidate. `decision.kernel_transfers` describes the staged candidate, even if CPU or direct CUDA won. Use `kernel_transfers = false` for the conventional staging path. With no mapping functions or unsupported PTX, a fresh calibration uses conventional copies. A cached staged choice must recreate its measured implementation.
- **Wide GPU products** use the [latency tuner](#split-k-for-wide-products) during a cache miss for a single FP32 product with enough workspace for its partial outputs and support for algorithm checks. `decision.tuned_wide` records whether tuning ran. `decision.split_parts` is the partition count if an extra split candidate won, otherwise zero. Set `tune_wide = false` to skip this startup work. The default 8 MiB workspace can fit four partial outputs at 256 × 2048.
- **Memory** is checked again before preparing a GPU runner. `device_limit` bounds the explicit parameter, input, output, scratch and workspace bytes. The check reserves room for the allowed workspace even if the selected algorithm needs less. Leave additional room for driver and library state.

Use explicit placement for runtime plans, resident inputs, manual replay, direct control over tuning and FP16. The measurements in [V04](../benchmarks/V04.md) show why placement depends on both dimensions and where the data starts.

## Replaying a request

For repeated inference on one request, call `enableReplay` once. It records the GPU operations on the request's fixed device buffers. The request still transfers each new input and waits for completion. Graph construction warms the operations with the current device input or zeros if no input has been supplied. The zero warmup does not make resident data available. Supply a real input with `upload` or a host call before `enqueue`.

```zig
try request.enableReplay();
try request.run(&x, &y);
const stream_ns = try request.elapsedNs();
try request.runSync(&next_x, &next_y);
```

The replay setting applies to `run`, `runSync`, `enqueue` and `enqueueHost`. The first and last timing events still surround each timed group. `runSync` uses a stream wait and invalidates old event times. `enqueueDevice` always dispatches directly at the caller's device addresses. An ordinary request without `enableReplay` keeps its original behavior.

### Mapped output for small host calls

For small packed FP32 results, the kernel can write directly to a page-locked result buffer in host memory. The CPU then copies the completed result to the caller. The request owns this buffer. The input still travels to the GPU so the same data can be reused across warps. See the [width-128 comparison](../benchmarks/NARROW.md).

```zig
// Once per request, for a packed model with at most 2 KiB of output.
try request.enableReplay();
try request.enableMappedOutput(2048);

// For each prediction, with ordinary caller-owned slices.
try request.runMapped(input, output);
const gpu_ns = try request.elapsedNs();
std.debug.print("CUDA event interval {d} ns\n", .{gpu_ns});
```

`enableMappedOutput(byte_limit)` checks the packed kernel and output size before pinning memory. It uses [CUDA host mapping](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html) and obtains the GPU address explicitly. A separate graph captures that address. Repeated setup reuses it. If mapping is unavailable, applications can use the original `run` path. On teardown, the request drains its stream and destroys the graph before freeing the buffer.

`runMapped` records the start event, uploads the current input, launches the graph and waits for its final event before copying to the caller. Wall time includes the CPU copy. Event time excludes it. Keep request-owned buffers private. The uploaded input remains available to `enqueue`. Because this call writes to host memory, `download` returns `OutputNotReady` until a new inference writes the device output. A failed wait leaves the caller’s output untouched and the request must be discarded.

### Adaptive resident submission

For short predictions, `resident.runGuarded(limit_ns)` starts locally. Enable timed replay first if the local path should capture both events. Otherwise it submits the start, graph and stop separately. After five of the last eight local calls exceed the supplied wall time in nanoseconds, the next 64 calls use `resident.run()` and its measured start-event handoffs. The local history then starts over. This policy tolerates a regular spike every fourth call. Call `initBurst` before use and keep the runner, request and model alive and at stable addresses. The helper is created during initialization and uses ordinary scheduling.

The `guard` counters distinguish calls on the regular path, slow calls, activations, calls made during recovery and the recovery calls left. The existing `stats` counters describe only calls through `run()`. Every prediction executes once and waits for its own completion. The limit selects the submission path for future work. It does not cancel a call or exclude its measurement.

For latency-sensitive, single-request inference with data already on the GPU, the [resident runner](../src/cuda/resident.zig) can move one graph launch to a waiting host thread after a burst of slow CUDA start events. Use the same request across calls to retain its timing history. The example assumes a prepared model, host input and output slices, a diagnostic value and a thread-safe `std.Io`.

```zig
var request = try model.request(&diagnostic);
defer request.deinit();
try request.upload(input);
try request.enableReplay();

var resident: ml.cuda.Resident(@TypeOf(request)) = .{};
try resident.init(&request, io);
defer resident.deinit();

try resident.run();
const gpu_ns = try request.elapsedNs();
std.debug.print("GPU time {d} ns\n", .{gpu_ns});
try request.download(output);
```

A local call normally runs `begin`, `enqueue` and `finish` on the caller. If two of the last eight local starts took more than 12 µs each, the next call hands `begin` and `enqueue` to a helper. The helper attaches to the request stream’s CUDA context. It returns control after launching the graph. The caller always records the final event on that stream and waits for completion. With `init`, after that one handoff, submission returns to the caller with a fresh history. The 12 µs setting comes from the [measured start-event delays](../benchmarks/EVENTS.md). The decision reads no CPU identifier and sets no affinity or priority.

For repeated stalls, replace the `init` call with `try resident.initBurst(&request, io)`. After the same trigger the helper may submit up to four consecutive starts and graph launches. A helper start taking more than 12 µs ends that sequence early. The caller still records a separate final event and waits on each call. During an active sequence, the helper briefly checks for another request before sleeping. It checks the clock every 64 spin hints and stops after 100 µs or 10,240 hints, whichever bound it reaches first. This trades some host CPU time for fewer wakeups.

The runner adds one normally scheduled thread per initialized runner, two host clock reads per call and a wakeup when it hands off work. The helper sleeps outside active handoffs. The GPU uses the same buffers, workspace, graph and two CUDA events throughout. Wall timing includes the handoff and completion wait. `gpu_ns` measures the CUDA event interval only.

Keep the runner, request and their parents at stable addresses. Use one caller at a time with the request’s CUDA context current. An upload between calls replaces the input. Do not overlap a call with other access to the request or its diagnostic. Deinitialize the runner before the request to join the helper. A failed launch is returned without retry. Discard a failed request. Ordinary `begin`, `enqueue` and `finish` remain available for applications that want no auxiliary thread or need multiple operations per group.

### Timing one resident call

After `enableReplay`, call `enableTimedReplay()` once to capture a graph with external start and stop events around one full dispatch. Upload the input before `runTimedReplay()`. That call launches the graph once and waits for its stop event. Use `elapsedNs()` for GPU time or time the entire call for wall latency. If the runtime lacks `cudaEventRecordWithFlags`, keep the ordinary `begin`, `enqueue` and `finish` sequence.

### Queuing repeated resident calls

On FP32 models, call `try request.enableQueuedReplay()` after `try request.enableReplay()` during preparation. This captures a second resident graph with 24 complete dispatches for a packed 128-wide layer or eight for other FP32 models, including any additional product, activation or output-copy nodes. It uses the request's fixed input and output addresses. The first `enqueue()` in a group launches immediately. Further calls can wait on the host until `request.queueWidth()` calls are ready. The request submits the group in one graph launch. `finish()` flushes any remainder as individual launches before recording the completion event. Host copies, explicit replay and borrowed device submissions also flush earlier work to keep stream order.

This is useful for throughput when the caller queues repeated work on the same resident buffers. Fifty calls execute fifty complete plans in four host launches for packed layers or eight for other FP32 models. Only the last result remains on the device. Keep ordinary replay if the caller requires immediate submission of every call. This option does not batch different inputs or reduce the number of products. Automatic host dispatch uses ordinary replay. Enabling the queue invalidates the previous timing and output but keeps any uploaded input. Capture can be retried after a failure. Discard a request after a failed launch. If another library submits work on this stream between `enqueue()` calls, keep ordinary replay so it sees every earlier submission.

### Replaying host transfers

For many predictions on changing caller buffers, prepare request-owned staging once. The example allows up to 4 MiB of pinned memory for input and output combined.

```zig
var request = try model.request(&diagnostic);
defer request.deinit();
try request.enableReplay();
try request.enableStagedReplay(4 << 20);
try request.runStaged(input, output);
const gpu_ns = try request.elapsedNs();
try request.runStagedSync(next_input, next_output);
```

The CPU copies the input to a pinned buffer that the GPU can address. One graph copies those words onto the device, runs the model, then copies the result back through the same [transfer kernel](../src/cuda/transfer.ptx). After a successful wait the CPU publishes the result to the caller. The current input and output remain on the device for reuse. A failed wait leaves the caller’s output untouched. Discard the failed request. `runStaged` records two events. CPU copies count toward wall time and fall outside the event span. With `enableStagedReplay`, `runStagedSync` waits for a single completion event and clears the previous timing. When external events are available, both paths capture completion immediately after the download in the graph. Otherwise the host submits the event separately. `disableStagedReplay` releases the dedicated graph, module and pinned storage.

For a request with exclusive use of its stream, call `enableStagedStreamReplay(byte_limit)` instead. The graph omits the completion event. `runStagedSync` waits directly on that stream and still copies out only after success. `runStaged` retains both CUDA events outside the graph. Switching between the two preparations on an active staged graph returns `error.StagingModeMismatch`. Call `disableStagedReplay()` before switching. The automatic runner owns its stream and defaults to this mode when using mapped transfer kernels. Set `stream_transfers = false` to keep event completion. The cache key includes this choice and `decision.stream_transfers` records what calibration used.

For a stable, disjoint pair of page-locked buffers, call `bindTransfers(input, output)` after `enableReplay`. Subsequent `run`, `runSync` and `enqueueHost` calls that match both addresses and lengths use a graph containing the upload, model and download. Changing either address uses separate transfers around the resident graph. Keep both buffers live through completion and until unbinding or request teardown.

For large caller-owned buffers, [registration](../src/cuda/registration.zig) can pin existing writable, whole-page allocations without making a staging copy. Only register dedicated pages you own. Both addresses and lengths must be page aligned. The example bounds the total at 128 MiB. Declare the registration first so Zig drains and destroys the request before unregistering the pages.

```zig
var pins: ml.cuda.Registration = .{};
defer pins.deinit() catch @panic("failed to unregister CUDA host pages");
try pins.init(&api, &diagnostic, input, output, 128 << 20);
var request = try model.request(&diagnostic);
defer request.deinit();
try request.enableReplay();
try request.bindTransfers(input, output);
try request.run(input, output);
```

Registration is opt-in. The application controls the lifetime of pinned memory, which reduces the pages available to the OS. Retain ordinary transfers for one-off calls or when the driver, memory budget or alignment rules prevent registration. If `deinit` fails, keep the API and affected buffers alive. Inspect `release_status` and `bytes` and retry cleanup before returning the pages to the allocator. This also applies if registering the second buffer and rolling back the first both fail.

For manual control, `capture` alone leaves normal submissions unchanged. After creating a request, upload a representative input. `capture` first runs a warmup, records the GPU operations and creates a reusable CUDA Graph executable. That executable refers to this request’s fixed buffers. Capture belongs outside the timed loop.

```zig
try request.upload(&x);
try request.capture();
try request.begin();
try request.enqueueReplay();
try request.finish();
try request.download(&y);
```

Upload a new input before the next `begin` to change the data. Repeat `begin` through `finish` to reuse the same data. Repeating `capture` reuses the executable. Calling `deinit` releases it with the request. If optional graph symbols are absent, `capture` and `enableReplay` return `CudaGraphsUnavailable` and ordinary `enqueue` remains available. [Replay tests](../tests/replay.zig) cover fresh inputs, concurrent requests, missing symbols and address changes, failed launches and capture cleanup.

## Tuning and precision

Use the fourth argument of `ml.cuda.prepare` to opt into each experiment separately.

| Option | Behavior and cost |
| --- | --- |
| `.{ .tune = true }` | The [tuner](../src/cuda/tune.zig) considers up to four supported configurations from the heuristic list within the workspace budget. It checks the candidates on a deterministic input against the first candidate, then times five rotating rounds of eight launches each. The prepared model keeps the lowest median and a per-product `tuning` report with IDs, workspace sizes, timings and selected index. Configurations may share an ID. |
| `.{ .tune_latency = true }` | Run the grouped tuner. If the first four supported configurations all require workspace, replace the last one with the first workspace-free heuristic that follows, when available. Eligible wide and square FP32 products can then use up to two slots for [split-K](#split-k-for-wide-products). Retain candidates whose grouped median is within 5% of the fastest. Rotate the finalists for three windows of 40 single products, one CUDA event pair and completion wait per product. Pick the lowest median of the three p95 values (38th sorted time per window). Ties favor the lower grouped median, then the earlier candidate. `window_p95_ns` stores each window and `single_p95_ns` stores its summary, with zero for unmeasured entries. This costs up to 480 extra launches at preparation. Event time excludes part of the host overhead, so check application wall latency separately. |
| `.{ .tune_latency = true, .split_k = false }` | Keep the earlier latency search and its existing workspace policy. This opts out of all additional split-K candidates. Vendor heuristics may still use their own internal partitioning. |
| `.{ .tune = true, .workspace_limit = 0 }` | Consider only algorithms needing zero library workspace. The tuner still allocates temporary input, output and reference buffers. Preparation can fail if the budget leaves no suitable algorithm. |
| `.{ .precision = .fp16 }` | Round both matrix operands to 16-bit floats. cuBLASLt accumulates in FP32. Bias, residuals, outputs and the public tensor format stay FP32. Preparation rejects nonfinite matrix weights and magnitudes above 65,504. |

FP16 uses the original parameter offsets. [Preparation](../src/cuda.zig) packs the rounded weights into their original slots, preserving the size of the parameter allocation. The [conversion kernel](../src/cuda/cast.ptx) narrows the input before each product. Each request adds two bytes per element of the largest product input. Large activations can overflow during conversion. Test the range and accuracy of each model, including intermediate results. [Optimization tests](../tests/optimization.zig) check rounding, bias precision, tuning with no workspace and device fallback.

### Split-K for wide products

In an M × K by K × N multiplication, K is the number of terms in each output dot product. **Split-K** divides those terms among groups of GPU threads. Each partition stores a partial FP32 result. cuBLASLt sums the partial results in FP32 before applying the bias and ReLU. The computation keeps the full FP32 descriptor. Summation order can change rounding.

[Latency tuning](../src/cuda/tune.zig) considers four or five partitions on 128 × 128 tiles for FP32 products where M and N are multiples of 128, K is at least 1024 and divisible by four, and the smaller output dimension is at most K/2. Four partial outputs need `16 × M × N` bytes. At M = 256 and N = 2048 that is 8 MiB **per concurrent request** when selected. The default workspace limit stays at 8 MiB. Preparation may use the full budget even if a different algorithm wins.

A five-part configuration needs `20 × M × N` bytes. At 256 × 2048, use `.{ .tune_latency = true, .workspace_limit = 10 << 20 }` to allow both candidates. The tuner first checks four parts. If supported and the budget permits, it checks five as well. K = 2048 leaves a remainder when divided by five, so the tuner verifies library support for the exact product and compares the result against the first heuristic. The extra candidate occupies a slot within the existing limit of four. A tighter budget preserves the four-part option when it fits. See the [worker and p99 measurements](../benchmarks/TAIL99.md).

Two additional shapes use one slot in the same four-candidate budget. Square products with width at least 1024 and divisible by 128 can try two partitions on a 128 × 128 tile. At 1024 this needs 8 MiB. For M from 16 through 64 in steps of 16, K ≥ 2048 and N ≥ 1024, with both K and N divisible by 128, the tuner can try a 128 × 32 tile in cuBLASLt's transposed view. It uses ten partitions through M = 32 and five above that. At width 2048 this costs 1.25 MiB for M = 16 and 2.5 MiB for M = 64. A workspace-free fallback retains its slot when the last candidate needs no workspace.

Preparation copies the first supported configuration and sets the tile, partition count, reduction method and pipeline stages. It checks the result against the actual descriptors, reads back the settings and enforces the workspace budget. Missing optional symbols, a rejected configuration or insufficient workspace leave the original candidates in place. Unexpected errors propagate. The reference stays first and the search still measures at most four candidates. The new one must pass the same numerical check, throughput cutoff and latency comparison.

The report’s `split_k_index` and `split_k_five_index` identify the original 128 × 128 four- and five-part candidates. Each is null when that configuration was unavailable. A non-null index equal to `selected` confirms that the tuner chose it. The algorithm ID alone cannot distinguish the configurations. `extra_split_index` and `extra_split_parts` identify the optional square or short-batch candidate. `selectedParts()` returns zero if a vendor heuristic won, even when it internally partitions K. The default heuristic path, grouped-only tuning and FP16 skip the additional candidates. See the [resident measurements](../benchmarks/RESIDENT.md).

## Limits and troubleshooting

- `ml.GraphPlan.init` is the CPU schedule builder. Its legacy `.device = .cuda` option still returns `UnsupportedDevice`. Build a normal plan, then call `ml.cuda.prepare` to bind it to the GPU. This separates CPU calls from device resource ownership.
- The public model uses two-dimensional, row-major FP32 tensors. Matrix dimensions must fit a positive signed 32-bit integer. Each scheduled result is limited to 2³² − 1 elements. The CPU shape and buffer checks still apply.
- A missing driver, runtime, library or required symbol fails at `Api.open`. A missing device fails at preparation. Inspect the Zig error and diagnostic for unsupported shapes, algorithm selection, allocation or launch failures. Asynchronous failures may surface at a later synchronization.
- The [Zig benchmark](../src/cuda_bench.zig) emits JSON with event and wall timings. The [collector](../benchmarks/cuda_collect.py) checks sample counts, order and checksums. The [trace extractor](../benchmarks/trace.py) checks the two-layer Nsight export. The [v0.4 report](../benchmarks/V04.md) includes commands and raw results for paired comparisons, tuning and replay.
