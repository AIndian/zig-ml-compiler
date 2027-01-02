# Roadmap to production inference in Zig

**Proposed release plan** · [Current code](docs/WALKTHROUGH.md) · [One-page overview](docs/COMPILER.pdf) · [Terminology](docs/WALKTHROUGH.md#roadmap-glossary)

The first release should run a trained dense network on either a CPU or an NVIDIA GPU. Given the same model and inputs, it should return results within a published error bound, explain its hardware choice, and report the time and memory required. Keep graph analysis, scheduling, code generation, resource ownership and the public interface in Zig. Call vendor math libraries through their C interfaces where they win on measured workloads.

**First decision to answer:** At what batch size does a GPU beat the CPU once copies and waiting are included? Answer separately for data already on the device and for requests that arrive in system memory. Keep CPU execution as the default. Callers with fixed models can now opt into measured selection.

## Starting point

At [4ad46a5](https://github.com/AIndian/zig-ml-compiler/tree/4ad46a5), Zig 0.17.1 compiles a single chain of fixed-size, row-major `f32` matrices. The [planner](src/plan.zig) folds bias and ReLU into each product. The [executor](src/root.zig) specializes calls into the [CPU kernel](src/cpu.zig). Inference uses caller-owned buffers. Seven tests cover selected shapes, operator order, fusion, and scratch reuse. There is no GPU path, file importer, or general graph scheduler yet.

**Local CPU observation, December 16, 2026.** Five independent invocations of `zig build bench -Doptimize=fast` on Windows x64 with a Ryzen 7 9800X3D reported 11,865, 11,889, 12,393, 13,361 and 12,142 ns per batch. The median of those five means was **12.142 µs**. Each run used 16 warmups and 1,000 timed calls for one `[16,128] × [128,128]` layer with bias and ReLU. The final checksum was always `228.2139`. These measurements exclude model preparation, vary with system load, and say nothing about GPU speed or individual request percentiles.

The first GPU test machine has an RTX 5090, compute capability 12.0, CUDA Toolkit 13.4 and driver 621.47. Record the actual library versions at run time. Treat this as one development configuration until other machines pass the same tests.

## Delivery order

| Milestone | Deliverable | Evidence required to move on |
| --- | --- | --- |
| 0.1 | Reference math and reproducible benchmarks | Reproduce the existing demo, archive per-call samples, catch a deliberately wrong output |
| 0.2 | Shared graph representation and CPU execution plan | Existing callers still build, branching graphs pass lifetime checks |
| 0.3 | Optional CUDA execution | CPU and GPU agree, both transfer scenarios measured, CPU-only build still works |
| 0.4 | Hardware selection and kernel tuning | Measured wins on held-out shapes and explicit fallbacks for losses |
| 0.5 | Bounded model import and portable deployment | Independent runtime agrees on supported models, malformed inputs fail safely |
| 1.0 | Qualified release | Publish a support matrix, performance report, recovery procedure and signed package |

These are proposed milestones and acceptance thresholds. No calendar dates or performance gains are assumed. Start CPU optimization and CUDA device discovery in parallel after 0.1. Integrate both through the 0.2 plan. Prototype import on that plan while tuning proceeds.

### 0.1 · Build a trustworthy comparison

**Implementation update, December 16, 2026.** The [first implementation](https://github.com/AIndian/zig-ml-compiler/commit/f80e390) adds the independent reference, rectangular fixture, per-call measurements and two-platform checks. See the [test and benchmark report](benchmarks/RESULTS.md) for the measured CPU results, limitations and follow-up work. The full release workload matrix below remains a later qualification goal.

1. Add `tests/reference.zig` with an independent, unfused interpreter. Accumulate products in `f64`, then apply bias and activation in order. Preserve the seven exact tests. Add at least 1,000 seeded, bounded random cases including negative inputs, mixed scales, cancellation, odd widths, empty dimensions and incompatible shapes. Save any failure as a small fixture.
2. Extend [bench.zig](src/bench.zig) to emit machine-readable samples. Include revision, Zig flags, hardware, software versions, thread count, seed, shape, precision and memory placement. Separate compile time, model preparation, first call, warm calls and peak memory. Retain the current command as a smoke test.
3. Run formatting, debug tests, optimized tests and the demo on Windows and Linux for each change. Keep timing comparisons on a quiet, dedicated machine. Use a small set of hand-computed examples to catch common mistakes shared by both implementations.

**First pull request:** add a rectangular `M=3, K=5, N=7` example with a different bias for each column. Check all 21 outputs with and without ReLU. Add the same shape to the benchmark and make the test fail when the bias order is reversed. Reuse that fixture for the first GPU test.

### 0.2 · Separate model meaning from execution

**Implementation update, December 16, 2026.** [The v0.2 development build](https://github.com/AIndian/zig-ml-compiler/commit/5e5629a) implements the CPU graph path and passes the residual and shared-value exit tests. See the [walkthrough](docs/WALKTHROUGH.md#2-turn-operations-into-an-execution-plan) and [paired benchmark report](benchmarks/V02.md). Runtime planning has a caller-selected limit on the number of nodes. The current executor accepts one input and one or more outputs. GPU placement and host/device transfers belong to 0.3.

| Stage | Zig component | Responsibility |
| --- | --- | --- |
| Graph | `src/ir.zig` | Give each tensor a stable ID, shape, type, layout and producer. Represent dependencies and outputs explicitly. Reject cycles, invalid dimensions and arithmetic overflow. |
| Optimization | `src/plan.zig` | Infer shapes, discard unused results, combine safe operations and compute each value's last use. Preserve an intermediate if a second consumer needs it. |
| Execution | `src/backend.zig` | Select a supported kernel, place buffers on a device, insert required copies and emit an inspectable execution plan. |

Keep the existing compile-time frontend. Make the graph verifier and planner usable at runtime as well, so imported files can supply dimensions without recompiling Zig. Replace alternating scratch buffers for general graphs with an allocator that reuses storage only after the last reader finishes. Keep the chain fast path when its assumptions hold.

**Exit test:** run a residual block `Y = ReLU(XW + b) + X`, plus a case where two branches read the same intermediate. Verify both against the interpreter. Check that simultaneously live tensors never overlap and that optimized and unoptimized plans agree. Include a plan dump showing shapes, offsets, device and fusion decisions.

### 0.3 · Run a complete network on the GPU

**Implementation update, December 17, 2026.** [The v0.3 development build](https://github.com/AIndian/zig-ml-compiler/commit/9b6d479) runs the shared graph on an RTX 5090 using full FP32 cuBLASLt products and separate GPU operations where necessary. The [CUDA guide](docs/CUDA.md) documents the opt-in API. The [report](benchmarks/V03.md) compares host and resident latency and links the transfer trace. The CPU remains the default. Automatic dispatch, tuning on additional GPUs and wider release qualification remain open.

Use [NVIDIA CUDA](https://developer.nvidia.com/cuda/gpus) first because the development machine can test it. Keep CUDA opt-in. A normal CPU build must compile and run without GPU headers, libraries or drivers.

1. **Bind and probe.** Use the `-Dcuda=true` option in [build.zig](build.zig). Isolate CUDA Runtime and cuBLASLt calls behind a narrow Zig module. Check driver, device capability and supported algorithms. Convert failures into Zig errors with operator, shape and device context.
2. **Prepare once.** A prepared model owns weights and the selected algorithms. A request owns its stream, temporary buffers and completion event. Upload immutable weights once. Budget workspace before launch, reuse buffers between completed requests, and release partially created resources on every error path.
3. **Compute correctly.** Start with full FP32 multiplication and accumulation. Use cuBLASLt for general matrix multiplication. Disable reduced-precision shortcuts for this baseline. First validate plain products, then bias and ReLU.
4. **Handle layout explicitly.** NVIDIA documents [restrictions on combined bias and activation for row-major output](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul). Test a column-major view of the same bytes using `Yᵀ = WᵀXᵀ`. Its `N` rows correspond to the original output columns. Validate the bias axis on the rectangular fixture. If a fused algorithm is unavailable, run a separate device operation or choose the CPU before starting. Never omit the bias or activation.
5. **Keep the chain resident.** Copy inputs once, run both demo layers without an intermediate host copy, and return only the requested outputs. Expose a device-buffer path for callers that already hold GPU data. An explicit GPU request must report failure. Automatic mode may choose CPU before execution and must report why.

**Exit test:** reproduce `[7.5, -2.5]` on the GPU and compare every supported fusion combination with the reference. Exercise missing devices, unsupported layouts, allocation failures and concurrent requests. Capture a timeline proving that no weights or intermediate activations cross the bus during a warm, device-resident run. Verify cleanup under injected failures.

### 0.4 · Optimize from profiles

**Implementation update, December 18, 2026.** The [v0.4 development build](https://github.com/AIndian/zig-ml-compiler/commit/27cae93) reuses weight vectors across rows, measures optional cuBLASLt choices, replays CUDA Graphs and supports FP16 operands with FP32 accumulation. [Automatic selection](docs/CUDA.md#choosing-a-device) includes transfer costs for fixed FP32 models. In the [benchmark report](benchmarks/V04.md), all 18 held-out input trials met the latency target across three calibrated shapes. CPU tiling and resident replay improved latency. Timed algorithm selection gave mixed results, so it remains opt-in.

Proceed to bounded import as a development milestone. Keep broader qualification open for more shapes, models and GPUs. Packed CPU weights, worker threads, a general PTX emitter, per-kernel profiling and automatic placement for runtime graphs still need separate evidence. The current conversion and pointwise PTX programs are fixed kernels.

| Work area | Implementation experiment | Keep it when |
| --- | --- | --- |
| CPU | Tile matrices for cache, pack reused weights, compute multiple rows per vector load and parallelize independent tiles above a measured size. | It beats the existing SIMD path including any required packing. Compare with an optimized CPU math library using the same thread count. |
| GPU | Time a bounded set of cuBLASLt algorithms and workspace sizes. Profile launch gaps and memory traffic. Try CUDA Graphs to replay repeated launch sequences. | Measured end-to-end latency falls within the memory budget. Compare to direct tuned cuBLASLt with identical post-processing and layout. |
| Generated kernels | For a measured bottleneck such as an unfused bias and activation pass, prototype Zig emission of [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/) and load it through the CUDA driver. Retain the library path. | Output checks, compile cost, device compatibility and sustained speed justify owning the kernel. |
| Precision | Offer FP16 or BF16 inputs with FP32 accumulation only when explicitly enabled and supported. Validate accuracy on representative trained models. | Each mode passes a published numerical and model-level accuracy budget. Keep FP32 as the reference mode. |
| Dispatch | Select CPU or GPU for the whole graph using batch, layout, precision, transfer cost and available memory. Cache choices by graph, device, driver, library versions and workspace limit. | Held-out cases confirm the selection. Invalidate stale entries and retain a deterministic default for unknown shapes. |

Use a CPU profiler for cache and thread behavior, NVIDIA Nsight Systems for the launch timeline, and Nsight Compute for individual kernels. Tune offline or during bounded preparation. Avoid tuning during a latency-sensitive request.

### 0.5 · Load models and ship a stable interface

**Implementation update, December 22, 2026.** The [v0.5 development build](https://github.com/AIndian/zig-ml-compiler/commit/73a3270) adds a bounded ONNX IR 9 / opset 13 reader written in Zig and a [versioned C interface](docs/DEPLOY.md) for CPU and CUDA. It accepts fixed FP32 dense networks, constant weights, restricted bias broadcasting and same-shape residuals. The [test and performance report](benchmarks/V05.md) covers four exported models, ONNX Runtime comparisons, resource limits, malformed inputs and clean installations. Both the C and Zig examples run from the installed tree. Deployment support is limited to the documented subset.

Release qualification follows below, including the full-day run, context recovery, hardware matrix, package signing and rollback checks.

Start with a documented [ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html), MatMul, Add and Relu subset for fixed shapes. Pin the supported operator version. Verify transpose flags, scaling and broadcast semantics. Return precise errors for unsupported cases. Limit input bytes, nesting, tensor count, dimensions and total memory before allocating. Disable external tensor files initially.

Add a versioned C-compatible interface around Zig with explicit create, prepare, run, wait and destroy operations. Document who owns each buffer and how long it must remain valid. Include a Zig example and a minimal C caller. Keep platform-specific handles private.

**Exit test:** compare at least three exported models with ONNX Runtime on identical inputs, including a residual block. Run malformed-file tests and randomized parser inputs under resource limits. Verify that old artifacts are rejected or upgraded explicitly. Test clean installs with and without CUDA.

### 1.0 · Qualify releases

**Implementation update, December 23, 2026.** [v1.0 development code](https://github.com/AIndian/zig-ml-compiler/commit/cb2020a) adds concurrent correctness and memory checks, simulated device loss and replacement workers, an opt-in nightly GPU workflow and [package verification](docs/PACKAGING.md). The Windows 24-hour test passed all 1,440 checkpoints on one RTX 5090. See the [qualification procedure](docs/QUALIFICATION.md) and [results against v0.5 and OxCaml](benchmarks/V10.md) for performance, hardware and release limits. Production release remains on hold.

**Follow-up, December 23, 2026.** [The next implementation](https://github.com/AIndian/zig-ml-compiler/commit/810b784) adds [22 workload measurements](benchmarks/MATRIX.md), including an automatic dispatch check and a direct cuBLASLt control. The [recovery drill](docs/RECOVERY.md) destroys a drained private CUDA context. The [rollback rehearsal](docs/PACKAGING.md#rehearse-a-signed-rollback) verifies signatures on two builds, rejects a modified archive and runs the older version again. [GPU workflows](docs/GPU_CI.md) can collect Windows and Linux evidence on provisioned machines. The [revised selector](https://github.com/AIndian/zig-ml-compiler/commit/80f8a17) improved the shape pass count from 13 to 15 out of 15. Individual latency trials improved from 61 to 65 of 75, below the required 68. A repeat restricted to a single logical CPU passed 70/75. Both large GPU products met the throughput target. A test key cannot authorize a production release. A drained context test leaves physical GPU failure and in-flight loss untested.

**December 24, 2026.** The [first update](https://github.com/AIndian/zig-ml-compiler/commit/f6d7c85) vectorizes small batches, compares direct and staged CUDA transfers and confirms sustained latency before caching the selected path. The [three standard runs](benchmarks/LATENCY.md) scored 70/75, 69/75 and 74/75 with normal scheduling verified for all 15 workers. Each cleared both GPU throughput thresholds. The release check now requires 70/75 for each five-process run. The next qualification should investigate CPU tail latency on an isolated host, repeat the matrix there and run the full-day workload on the candidate revision. Production remains on hold.

**Repeatability update, December 24, 2026.** The [new build](https://github.com/AIndian/zig-ml-compiler/commit/64552cb) prepares a bounded copy of dense CPU weights for repeated calls. Under normal scheduling it passed **74/75, 74/75 and 71/75** trials. All 75 trials at width 128 passed, up from 65/75. The [report](benchmarks/CONSISTENCY.md) records each miss, GPU timing regressions and the original comparisons. The [GPU workflow](docs/GPU_CI.md) now requires three independently passing runs for performance qualification. Dedicated-host qualification, a full day on the candidate and approved release signing remain open.

**GPU latency update, December 25, 2026.** The [replay build](https://github.com/AIndian/zig-ml-compiler/commit/35be8e0) passed **74/75, 73/75 and 74/75** trials under normal scheduling. All three runs passed both throughput checks and all 15 shape medians. All eight previously flagged GPU timings improved across the series. Two queued p95 regressions and one host median regression at width 128 still require investigation. The [report](benchmarks/GPU_TAILS.md) includes an alternating comparison of ordinary dispatch and replay. The stress worker now exercises both paths in every round. Keep production on hold until dedicated-host review, a full day on the candidate, recovery qualification and signing approval are complete.

**Width-128 update, December 25, 2026.** The [packed FP32 build](https://github.com/AIndian/zig-ml-compiler/commit/6df8df4) scored **75/75, 74/75 and 73/75** under normal scheduling. Each run passed all 15 shape medians and both throughput targets. The three previous width-128 flags cleared under the repeated-regression rule. Pooled queued tails still worsened on the shared desktop, and four other GPU timings crossed the review thresholds. The [measurements](benchmarks/WIDTH128.md) include the slower workers and five independent paired comparisons. Keep release on hold pending dedicated-host investigation, full-day qualification on the candidate, recovery coverage and signing approval.

**GPU p95 update, December 26, 2026.** The [queue-enabled build](https://github.com/AIndian/zig-ml-compiler/commit/7fe8cd6) passed **73/75, 75/75 and 74/75** latency trials with normal scheduling, all shape medians and both throughput tests. Pooled p95 improved 50.1% for direct 1024 square, 39.0% for resident 1024 square, 78.4% for queued residual inference and 5.2% for resident 256 × 2048. The [report](benchmarks/POOLED_P95.md) covers all three iterations and the additional preparation cost. The last case remains above the original 69.08 µs review limit in every run. Trace that case on a dedicated GPU, repeat the full-day stress and recovery checks on the candidate and obtain signing approval before release.

**Resident GPU update, December 26, 2026.** The [split-K build](https://github.com/AIndian/zig-ml-compiler/commit/749387e) passed **75/75, 75/75, 75/75, 75/75, 73/75 and 75/75** under normal scheduling. All six runs passed both throughput checks and every shape median. Pooled 256 × 2048 resident p95 fell from 98.4 to 76.3 µs. The first series cleared the repeated regression check for that case, but all three confirmation runs exceeded 69.08 µs. The [report](benchmarks/RESIDENT.md) compares the same model with and without the new candidate, separates host submission from waiting and lists the other regressions. Keep release on hold. Repeat the fixed comparisons with a dedicated GPU and trace the slow submissions, then qualify the final candidate for a full day, verify recovery and obtain signing approval.

**CUDA event update, December 26, 2026.** [Adaptive submission](docs/CUDA.md#adaptive-resident-submission) reduced pooled 256 × 2048 resident p95 from 76.3 to 53.6 µs. [All six five-process runs](benchmarks/EVENTS.md) stayed strictly below 69.08 µs and passed **75/75, 75/75, 75/75, 72/75, 75/75 and 75/75** under normal scheduling. Both throughput checks and all 15 shape medians passed each time. Four individual processes exceeded the p95 limit and pooled p99 rose from 226.3 to 247.2 µs. Investigate these outliers and the three first-series regressions on a dedicated GPU. Repeat the full-day test and recovery checks on the final candidate and obtain signing approval before release.

**Worker latency update, December 27, 2026.** [Six runs](benchmarks/TAIL99.md) passed **73/75, 73/75, 73/75, 75/75, 75/75 and 75/75** under normal scheduling. All 30 workers kept 256 × 2048 resident p95 below 69.08 µs, up from 26. Pooled p95 fell from 53.6 to 48.0 µs and p99 from 247.2 to 151.7 µs. The [new checks](docs/QUALIFICATION.md#performance-qualification) enforce the worker limit and an explicit pooled p99 ceiling. Keep release on hold. Repeat the paired p99 study on a dedicated GPU and investigate the 4 × 128 host median and 256 × 128 resident p95 regressions in the confirmation series. Complete the full-day run, recovery checks and production signing approval on the final candidate.

**Width-128 update, December 28, 2026.** [Mapped output and the larger packed kernel](benchmarks/NARROW.md) cleared both repeated regressions. In the three confirmation runs, pooled 4 × 128 host median fell from 26.0 to 16.5 µs and 256 × 128 resident p95 from 55.1 to 37.7 µs. Dispatch scored **69/75, 74/75, 73/75, 74/75, 73/75 and 72/75** under normal scheduling. The last five passed independently. Both width-128 limits held in the last four. Keep release on hold. Investigate automatic p95 at 1 × 512 and 64 × 128, the first run’s six dispatch misses and the early GPU outliers. Recheck on a dedicated machine and repeat endurance and recovery validation on the final candidate before production signing.

**Automatic dispatch update, December 28–29, 2026.** The [lossless CPU panel build](benchmarks/AUTO95.md) passed **75/75 in three consecutive runs** under normal scheduling. All 15 workers passed both automatic p95 targets. Pooled p95 fell from 7.2 to 3.9 µs at 1 × 512 and 11.3 to 7.0 µs at 64 × 128. The paired 64 × 128 p95 still warrants investigation. After those checks, the [24-hour validation](benchmarks/AUTO95.md#full-day-validation) passed all 1,440 checkpoints with 2,063,077,302 verified predictions, zero fallbacks and zero outstanding tracked bytes at exit. Keep production on hold pending investigation of 40 other latency flags on a dedicated system, hardware coverage and signing approval.

**Latency review, December 29–30, 2026.** The [wide GPU build](benchmarks/FORTY.md) passed **75/75 in three consecutive runs** under normal scheduling and cleared 35 of the 40 original repeated flags. All original host and queued checks met their limits in every final run. Automatic p95 at 256 × 2048 fell from 504.1 to 333.9 µs. Keep release on hold. Investigate the residual median and p95, resident p95 at 16 × 128, 16 × 2048 and 64 × 2048, and new p95 misses at 3 × 5 × 7 resident and 1024 square direct. Recheck automatic p95 at width 128. The current revision passed short stress and recovery checks. Repeat full-day validation on the eventual release candidate.

**GPU follow-up, December 30, 2026 – January 2, 2027.** The [seven-check report](benchmarks/SEVEN.md) records 74/75, 71/75 and 72/75 dispatch passes under normal scheduling. The previous build scored 73/75 in a same-day control. The residual median passed three times, direct 1024-square p95 passed once and five resident p95 checks missed every run. There were 23 additional repeated flags. Keep release on hold. Investigate the sustained changes in CUDA completion time, including the direct control, with interleaved baseline measurements on an idle GPU. Require three 75/75 runs, all seven limits in each and no other repeated flags. Repeat full-day validation on the release candidate. The current build passed short stress, memory and context recovery checks.

**January 2, 2027 confirmation.** [Three fresh runs](benchmarks/SEVEN_CONFIRM.md) of the same compiler passed 225/225 dispatch trials under normal scheduling, all 45 shape checks and all six throughput checks. The residual median and tiny resident p95 passed three times. Direct 1024-square p95 passed twice and residual p95 once. Resident p95 missed all three runs at 16 × 128, 16 × 2048 and 64 × 2048. The GPU and automatic dispatch scan found 13 other repeated flags. Keep release on hold. Prioritize the delay outside the CUDA event interval at 64 × 2048 and test algorithm selection against end-to-end p95. Require all seven limits in each of three 75/75 runs and no other repeated flags before full-day validation.

- Run correctness tests on every change and nightly on each supported GPU configuration. Use a self-hosted GPU runner for trusted revisions. Publish exact tested combinations of OS, architecture, toolkit, driver, Zig and precision.
- Run a 24-hour mixed-size workload with concurrent requests. Require zero wrong results, crashes or outstanding allocations after teardown. Compare warmed memory high-water marks against the configured limit. Test device loss and a full worker restart.
- Expose structured errors, per-backend latency, peak memory, selection reasons and fallback counts. Keep inputs and weights out of logs. Demonstrate disabling a faulty backend and rolling back to the previous package.
- Ship reproducible build instructions, dependency notices, checksums, signed artifacts and a compatibility policy. Block release on any unresolved correctness failure or unexplained performance regression.

## Measurement and release criteria

Use these **initial targets** to decide what to investigate or release. Revisit them with representative customer models before declaring 1.0.

| Test family | Shapes or workload | What it catches |
| --- | --- | --- |
| Tiny and irregular | Demo, `3×5×7`, `17×127×131` | Launch overhead, transposes, bias direction, SIMD tails |
| Batch sweep | `M = 1, 4, 16, 64, 256` with `K = N = 128, 512, 2048` | CPU/GPU crossover for each residency mode |
| Large product | `1024×1024×1024` and `4096×4096×4096` | Sustained compute rate and workspace pressure |
| End to end | Two-layer demo, three-layer dense model, residual model | Copies, fusion, concurrency and memory reuse |

Shapes are `M×K×N` for `[M,K] × [K,N]`. Rotate reserved shapes and models that the tuner never sees.

**Accuracy.** For bounded FP32 tests, begin with `abs(actual − reference) ≤ 1e-5 + 1e-4 × abs(reference)` per element. Preserve exact small integer examples. Analyze cancellation and long reductions separately before changing tolerances. Define expected behavior for NaN, infinity and signed zero. A checksum alone cannot establish correctness.

**Timing.** Use at least five independent processes, 20 warmups and 1,000 measured calls per process for release comparisons. Record individual samples, median, p95, p99, examples per second and peak host/device bytes. For [GPU timing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing), bracket work with events in the same stream and wait for the final event. Also time host submission through completed output with a wall clock. Report cold setup, resident execution and host-to-host latency separately. Measure queued throughput separately from single-request latency.

**Decision rules.** Compare paired runs on the same machine and precision. Investigate a median slowdown above 5% or p95 slowdown above 10% on any core workload, confirmed in two reruns. For large resident products, target at least 90% of direct tuned cuBLASLt throughput. For automatic selection under normal scheduling, require latency within 10% of the faster eligible host path on at least 70 of 75 held-out trials and 14 of 15 shape medians. Require three consecutive five-process runs on the same build and host to pass independently. Use the [release check](docs/QUALIFICATION.md#performance-qualification) to verify scheduling, timing order and thresholds. Require a documented explanation and release decision for misses. Publish raw samples alongside results.

## After the first release

Add another GPU backend only when dedicated hardware and maintainers can run the same qualification suite. Evaluate AMD ROCm or Vulkan compute against actual deployment needs. Extend the graph to dynamic batch sizes, convolution, attention and quantized inference in separate proposals with model-specific tests. Training and distributed execution require separate designs.
