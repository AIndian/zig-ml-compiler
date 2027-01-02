# How the Zig ML compiler works

[One-page PDF](COMPILER.pdf) · [Roadmap](../ROADMAP.md) · [Zig notation](#reading-zig) · [Roadmap glossary](#roadmap-glossary)

Start with [the example](../src/main.zig). It takes two rows of numbers and predicts **7.5** for the first and **−2.5** for the second. This guide traces every operation, then explains how the compiler avoids storing unnecessary results. Source ranges refer to [the v1.0 development build](https://github.com/AIndian/zig-ml-compiler/tree/cb2020a).

## What gets compiled?

**Machine learning (ML)** uses parameters learned from data to make predictions. A **model** specifies the calculations and parameters. **Training** adjusts those parameters. **Inference** uses fixed parameters on new inputs. This repository demonstrates inference with hand-picked parameters, so you can check it with pencil and paper.

A **compiler** translates a description into something a machine can execute. Here you express the model with Zig data structures. During the build, `ml.compile` checks that description and returns a new Zig type with a specialized `run` function. Zig builds the function into native machine instructions. This is **ahead-of-time (AOT)** compilation. You can change the input and weight values at runtime. For this static API, changing dimensions or operators requires rebuilding. The runtime API can instead verify and prepare another schedule in the same process.

| When | Path through the source | What you get |
| --- | --- | --- |
| Build setup | [build.zig](../build.zig) selects a target and connects modules | A program or test to build |
| Compile time | [main.zig](../src/main.zig) declares the model → [root.zig](../src/root.zig) calls [plan.zig](../src/plan.zig) | Two specialized calls with known buffer sizes |
| Runtime | `main` supplies the numbers → `Model.run` selects buffers → [cpu.zig](../src/cpu.zig) computes the values | Two predictions |
| Performance measurement | [bench.zig](../src/bench.zig) uses the same compiler for a larger layer | Mean time per batch and an output check |

## 1. Work through the example

A **tensor** is an array with one or more dimensions. A **matrix** is a two-dimensional tensor. Its **shape** is rows × columns. Each input row is one example and each column is a **feature**, a numeric property. A **batch** is the group of rows processed together. **Static** means the dimensions are fixed at build time. **Row-major** means memory holds the first row, then the second, and so on.

A **dense layer** connects every input feature to every output feature through a **weight**, a multiplier. A **bias** adds one constant per output column to every row. Repeating the shorter bias vector across rows is called **broadcasting**. An **activation** changes the weighted result. **ReLU** stands for rectified linear unit and computes `max(value, 0)`. It keeps positive numbers and replaces negative numbers with zero.

[Lines 4–10](../src/main.zig#L4-L10) declare the five operations. [Lines 12–22](../src/main.zig#L12-L22) supply four input values, thirteen parameters and two writable arrays. Here is the full calculation. Brackets in each result column show one row.

| Step | Transformation | First example | Second example |
| --- | --- | --- | --- |
| Input | Two features per row | `[1, 2]` | `[−2, 1]` |
| 1. Matrix product | Multiply by `W₁ = [[1, −1, 1], [0, 1, 2]]` | `[1, 1, 5]` | `[−2, 3, 0]` |
| 2. Add bias | Add `[1, 0, −1]` | `[2, 1, 4]` | `[−1, 3, −1]` |
| 3. ReLU | Clamp negative values to zero | `[2, 1, 4]` | `[0, 3, 0]` |
| 4. Matrix product | Multiply by the column `[2, −1, 1]ᵀ` | `[7]` | `[−3]` |
| 5. Add bias | Add `0.5` | **`[7.5]`** | **`[−2.5]`** |

A **dot product** multiplies matching entries and adds the products. For example, the first row's third hidden feature is `1×1 + 2×2 − 1 = 4`. The final projection gives `2×2 + 1×(−1) + 4×1 + 0.5 = 7.5`. A **hidden layer** is an intermediate result inside the model. The second layer has no ReLU, which is why the negative prediction survives. Superscript `T` means **transpose**, exchanging rows and columns.

### Where the 24 bytes come from

A **buffer** is a contiguous region of memory. Each `f32` is a 32-bit floating-point number occupying four bytes. **Scratch** is writable temporary memory that can be reused. The **heap** is memory requested dynamically from an allocator. The caller supplies all four buffers, so `run` makes no heap allocations.

| Buffer | Contents | Elements | Bytes |
| --- | --- | ---: | ---: |
| `input` | Two rows of two features | 4 | 16 |
| `params` | Six weights, three biases, three weights, one bias | 13 | 52 |
| `scratch` | The two rows of three hidden features | 6 | 24 |
| `output` | One prediction per row | 2 | 8 |

The four arrays total **100 bytes** of numeric data. The demo prints only the 24 scratch bytes. [Lines 24–31](../src/main.zig#L24-L31) create a separate 256-byte text buffer, format the kernel count, scratch size and predictions, then flush the writer to standard output. Flushing sends any buffered text to the console. The displayed operation count `5` is literal text. Update it if you edit the example.

## 2. Turn operations into an execution plan

A **graph** describes how calculations depend on one another. Each calculation is a **node**. An **edge** connects a result to its reader. A directed acyclic graph (DAG) allows branches and joins as long as no result depends on itself. The compiler's **intermediate representation** (IR) is the set of Zig types that describe these relationships.

The original [`compile` function](../src/root.zig#L18-L23) accepts a chain. [`lower`](../src/plan.zig#L16-L32) turns each operation into a node reading the previous value. It keeps the older grammar, including the rule that bias must immediately follow a product. [`compileGraph`](../src/root.zig#L26-L31) accepts explicit edges. Both use [`GraphPlan`](../src/plan.zig#L36).

| Stage | What the code does | Why it matters |
| --- | --- | --- |
| [Graph definition](../src/ir.zig#L24-L61) | Tensor 0 is the input. Tensor `i + 1` comes from `nodes[i]`. A product, bias or ReLU reads one tensor. Add reads two with identical shapes. | IDs stay stable when the order changes. A node may refer to a producer declared later. |
| [Validation](../src/ir.zig#L67) | Check the node limit, input shape, references, type, layout and parameter lengths. A buffer must fit in addressable bytes. | Invalid nodes fail even if optimization would have removed them. |
| [Shape inference](../src/ir.zig#L99) | Schedule nodes once their inputs have known sizes. If a pass makes no progress, report a cycle. Assign each requested output an offset in the result buffer. | Each producer runs before its readers. The caller selects the output order. |
| [Reachability](../src/plan.zig#L72) | Trace dependencies backwards from outputs. Count readers of retained values. | Unused operations disappear. Their parameters keep their declared positions so the optimized and unoptimized plans take the same weights. |
| [Fusion](../src/backend.zig#L24) | Combine a product with a following bias or ReLU only when the intermediate has one consumer and is not exported. | This avoids extra stores. Bias cannot move across ReLU because it may change the answer. |
| [Lifetime analysis](../src/plan.zig#L113) | Walk the final schedule to find the last kernel that reads each tensor. | Storage can be reused once that reader finishes. |

Choose at least one output and list each ID only once. The compiler concatenates results in the requested order. A graph can return its input by including ID 0. For example, a graph with no operations and `outputs = &.{0}` simply copies its input.

The demo's first product starts at parameter index 0 and its bias at 6. The second product starts at 9 and its bias at 12. A **kernel** is a compute routine. Five operations become two kernels. ReLU is **idempotent**, meaning a second application leaves the result unchanged.

## 3. Generate the calls and reuse memory

[`backend.zig`](../src/backend.zig) maps each step's input and result IDs to slots in the input, scratch or output buffers. [`apply`](../src/backend.zig#L75) selects the numerical routine. The kernel writes an exported result directly to its output slot. If the caller requests the input too, [`exportInput`](../src/backend.zig#L100) copies it to the designated range.

- **Static execution.** [`specialize`](../src/backend.zig#L111) returns a type with `plan`, `kernel_count` and the four buffer lengths. The generated `run` expands the schedule with `inline for`. For one output, `output_shape` is its matrix shape. For multiple outputs it is `null`. Read each requested tensor's shape and `output_offset` from `Model.plan.tensors[id]`.
- **Runtime execution.** `try ml.GraphPlan(32).init(graph, .{})` verifies a graph of up to 32 nodes and returns a self-contained plan. The caller can discard the node list after planning. Size the buffers using the length fields. Call `try plan.run(input, params, scratch, output)`. [Runtime checks](../src/plan.zig#L179) verify exact input, parameter and output lengths, minimum scratch length and overlap before writing. Reuse a plan for new data with the same shape. Prepare a new plan if dimensions change.
- **Limits.** Plan memory scales with the chosen capacity, separately from inference scratch. Choose a realistic bound, especially for stack storage. Forward-reference scheduling and storage allocation can each take quadratic time in the worst case. Both backends accept one external input and two-dimensional row-major `f32` tensors. Use [CUDA preparation](CUDA.md) for GPU execution. Column-major model storage and external FP16 tensors are unsupported. GPU multiplication can [round its operands internally](CUDA.md#tuning-and-precision).

### Reading the plan dump

Run `zig build plan`. [`inspect.zig`](../src/inspect.zig) prints the following schedules using [`dump`](../src/backend.zig#L135). Offsets count floats starting at zero. `live_through` is inclusive and names the last internal use, or the producing step when there is no later reader. Exported results remain available to the caller.

**Residual.** In `Y = ReLU(XW + b) + X`, the input skips ahead to the final addition. On two rows of two values, the unoptimized plan needs four steps and eight temporary floats. The optimized plan needs two steps and four floats. With the [test inputs](../tests/graph.zig), the output is `[2, 2, -3, 9]`. The negative value survives because the last addition happens after ReLU.

**Fork.** In `H = XW` and `Y = ReLU(H + b) + HW2`, two branches need the raw product H. Changing H in place would corrupt the second branch. The planner leaves the product unfused. The test produces `[4, -1, 11, -22]`.

| Step | Result | Destination | Last internal use |
| ---: | --- | --- | ---: |
| 0 | `H = XW` | scratch 0–3 | 3 |
| 1 | `H + b` | scratch 4–7 | 2 |
| 2 | `ReLU(H + b)` | scratch 8–11 | 4 |
| 3 | `HW2` | scratch 4–7 | 4 |
| 4 | Sum of both branches | output 0–3 | 4 |

[The allocator](../src/plan.zig#L133) reuses indices 4–7 at step 3 because the bias result's last reader finished at step 2. It must keep 0–3 through step 3. For a chain it alternates between opposite ends of a buffer sized to the largest sum of neighboring intermediate lengths. A single fused layer needs no scratch.

**Caller rule.** Writable scratch and output must be separate from each other and both read-only arrays. Overlapping storage is called **aliasing**. The static API relies on this contract. The runtime API returns `OverlappingBuffers` for conflicts.

## 4. Execute a layer on the CPU

[`src/cpu.zig`](../src/cpu.zig) contains the numerical routine. A **CPU** is the central processing unit. **SIMD** means single instruction, multiple data. It can perform the same arithmetic on several numbers together. Each position in a vector is called a **lane**. A **scalar** is one number.

- [Lines 1–23](../src/cpu.zig#L1-L23) choose the vector width. `m` is the number of input rows, `k` the number of features being summed and `n` the output width. `[m,k] × [k,n]` produces `[m,n]`.
- [Lines 25–78](../src/cpu.zig#L25-L78) compute a **tile**, a rectangle of results. Each row broadcasts one feature across several vectors of neighboring weights. Independent sums let the CPU work on several columns at once. Each result still accumulates features in order, then applies scaling, bias and ReLU when requested.
- [Lines 82–123](../src/cpu.zig#L82-L123) cover full tiles of four or eight rows first. For smaller batches and remaining rows, the kernel takes groups of four, two or one and processes more columns at a time. For example, with 16 lanes one row can compute 128 columns together.
- [Lines 124–157](../src/cpu.zig#L124-L157) handle the **tail**, the remaining columns. Each row resumes after its last completed tile. Full vectors run before individual scalar columns.

## 5. Read the benchmark and tests

[`src/bench.zig`](../src/bench.zig) is a **microbenchmark**, a focused timing experiment for one part of the system. It measures a larger model than the demo.

| Source | Purpose |
| --- | --- |
| [1–18](../src/bench.zig#L1-L18) | Run the original smoke benchmark or select three shapes with `--samples`. The latter writes one JSON object per shape to standard output. |
| [20–39](../src/bench.zig#L20-L39) | Compile a specialized layer for each shape. Fill the buffers deterministically, then time the first inference separately. |
| [41–54](../src/bench.zig#L41-L54) | Run 20 warmups and 1,000 measured calls. `doNotOptimizeAway` keeps observable work inside the loop. The smoke test reads the clock around the entire loop. Sampling adds two clock reads per call. |
| [56–71](../src/bench.zig#L56-L71) | Compute a checksum. For the tiny case, also time 100 groups of 128 calls so even a coarse clock can measure useful work. |
| [72–100](../src/bench.zig#L72-L100) | Export metadata, timings in nanoseconds and final predictions, or print one mean time and checksum. A nanosecond is one billionth of a second. |

A **checksum** is a quick summary. Swapping two predictions preserves their sum, so a matching checksum cannot prove correctness. The **mean** is total time divided by calls. It does not reveal the slowest calls. This benchmark provides no GPU measurements.

| Test location | What a failure could mean |
| --- | --- |
| [plan.zig 200](../src/plan.zig#L200) | Empty dimensions, incompatible shapes or oversized buffers escaped validation. |
| [plan.zig 212](../src/plan.zig#L212) | The chain frontend accepted an empty operation list, a missing product, repeated bias or bias after ReLU. |
| [root.zig 33](../src/root.zig#L33) | A single fused layer consumed scratch, mishandled duplicate ReLU or produced the wrong values. |
| [root.zig 48](../src/root.zig#L48) | Alternating buffers, parameter offsets or a second call using the same scratch produced stale results. |
| [root.zig 70](../src/root.zig#L70) | A wider layer late in a two-row network needed more live storage than planned. |
| [cpu.zig 159](../src/cpu.zig#L159) | A narrow, full-vector or mixed-width product differed from simple scalar loops for one of four bias/activation combinations. |
| [cpu.zig 190](../src/cpu.zig#L190) | Adding bias too early lost it during cancellation. In `f32`, adding 1 to `10²⁰` can round away. Summing `10²⁰` and `−10²⁰` first preserves the later bias of 1. |
| [cpu.zig 202](../src/cpu.zig#L202) and [231](../src/cpu.zig#L231) | A short batch skipped a result, overwrote a neighboring value or changed the order of additions. |
| [cpu.zig 250](../src/cpu.zig#L250) | A full tile, a partial row or a partial column differed from a scalar result. |
| [plan.zig 222](../src/plan.zig#L222) | The compiler missed an empty dimension or incompatible inner width across 128 seeded trials. |
| [reference.zig 46](../tests/reference.zig#L46) | A hand-computed 3×5×7 layer was wrong, or its first output failed to expose deliberately reversed bias. |
| [reference.zig 96](../tests/reference.zig#L96) | The compiled result diverged from independent, unfused 64-bit calculations on a generated graph. |

The [reference interpreter](../tests/reference.zig#L6-L39) alternates two arrays and executes one operator at a time. It consumes the parameter stream directly so a planner offset error does not propagate into the expected answer. [The comparison](../tests/reference.zig#L41-L44) allows a small absolute error near zero and a relative error that grows with the expected magnitude. [The generator](../tests/reference.zig#L80-L95) uses a repeatable seed and records any numerical mismatch in `reference-failure.txt`.

[Graph tests](../tests/graph.zig) retain every tensor independently in 64-bit precision. They check the residual and fork against hand calculations. Another 300 seeded cases exercise static and runtime plans with optimization enabled and disabled. Guard values before and after scratch detect out-of-bounds writes. [Schedule tests](../tests/schedule.zig) cover malformed graphs, exported values, dead nodes, runtime buffer checks and 128 additional generated DAGs. The last test scans future reads independently and rejects overlap between live tensors.

[The residual benchmark](../src/graph_bench.zig) times two static schedules and the optimized runtime executor after planning. It checks every prediction against exact integer arithmetic and prints one JSON object per variant. The Linux driver rotates their order between processes. See the [v0.2 report](../benchmarks/V02.md) for the protocol.

## 6. Build and repository files

The [ONNX tests](../tests/onnx.zig) mutate serialized fields, truncate the demo at every byte and parse 4,096 random or modified inputs with a fixed allocator. They also check a cancellation case on CPU and CUDA. [C interface tests](../src/c_api.zig) check ABI versions, null and overlapping buffers, model ownership and the run/wait sequence.

The [CUDA guide](CUDA.md) covers every GPU source file, the 17-test CUDA suite, device memory and the commands to reproduce the transfer trace.

| File | Why it exists |
| --- | --- |
| [build.zig](../build.zig) | Defines `ml`, six test roots and an optional CUDA suite. It wires the demos, plan inspector, deployment artifacts and benchmarks. Steps ending in `-bin` install executables for repeated runs. |
| [build.zig.zon](../build.zig.zon) | Package metadata in Zig Object Notation. It sets the name, version `1.0.0-dev`, minimum Zig version, stable package identity (fingerprint) and included paths. The package list controls Zig distribution, independently of what Git tracks. |
| [.zigversion](../.zigversion) | Records `0.17.1` for developers and version managers. It does not install Zig. |
| [.gitignore](../.gitignore) | Keeps the two possible local compiler cache directories, `zig-out/` build products and the local `.tools/` installation out of Git. A cache stores reusable results to speed up later builds. |
| [.gitattributes](../.gitattributes) | Git uses LF (line feed) endings for text and preserves ONNX files as binary data. |
| [tests/reference.zig](../tests/reference.zig) | The correctness oracle, a slower independent calculation used to check the optimized math. |
| [.github/workflows/zig.yml](../.github/workflows/zig.yml) | Continuous integration runs CPU tests, installed C and Zig callers, demos and smoke benchmarks on Windows and Linux. It compiles the CUDA modules on both hosts and the OpenBLAS comparison on Linux. GPU execution is tested separately. |
| [benchmarks/collect.py](../benchmarks/collect.py) | A Linux driver that builds executables, rotates process order, records memory and checks FP32 results against exact integer arithmetic. |
| [benchmarks/ox_dense.ml](../benchmarks/ox_dense.ml) | An independent eight-lane OxCaml implementation of the 16×128×128 case for comparison. |
| [benchmarks/clock.c](../benchmarks/clock.c) | Exposes the monotonic system clock to OxCaml and aborts if a required SIMD instruction fails to lower. |
| [benchmarks/RESULTS.md](../benchmarks/RESULTS.md) and [raw JSON](../benchmarks/v0.1-linux.json) | Preserve the historical v0.1 experiment. |
| [benchmarks/V02.md](../benchmarks/V02.md), [dense samples](../benchmarks/v0.2-linux.json) and [residual samples](../benchmarks/v0.2-residual.json) | Compare v0.2 with v0.1 and OxCaml under the same conditions, then measure the impact of graph optimization. |
| [benchmarks/V03.md](../benchmarks/V03.md), [GPU and host timings](../benchmarks/v0.3-cuda.json), [CPU comparison](../benchmarks/v0.3-linux.json) and [timeline](../benchmarks/v0.3-timeline.csv) | Document v0.3 latency, throughput, copy traffic and comparison with v0.2 and OxCaml. |
| [README.md](../README.md) | Quick start, model declaration and current scope. |
| [src/bench_reference.zig](../src/bench_reference.zig) | Computes expected values from a repeating integer pattern. Before measurement, filling GPU output with invalid numbers exposes a missing write. |
| [src/cuda_bench.zig](../src/cuda_bench.zig), [cuda_collect.py](../benchmarks/cuda_collect.py) and [compare_cuda.py](../benchmarks/compare_cuda.py) | Time CPU, GPU and queued work. Validate the samples and compare alternating builds from two commits. |
| [src/tune_bench.zig](../src/tune_bench.zig) and [tune_collect.py](../benchmarks/tune_collect.py) | Separate calibration from timed calls. Compare the cached choice, tuned products, direct library calls, replay and FP16. |
| [src/cuda_demo.zig](../src/cuda_demo.zig) and [trace.py](../benchmarks/trace.py) | Run the two-layer network and check an Nsight trace for extra transfers and the graph node sequence. |
| [src/blas_bench.zig](../src/blas_bench.zig) and [blas_collect.py](../benchmarks/blas_collect.py) | Compare the CPU layer with OpenBLAS on one Linux CPU, including bias and ReLU. |
| [src/accuracy.zig](../src/accuracy.zig) and [accuracy.py](../benchmarks/accuracy.py) | Python trains two classifiers and writes a test fixture. Zig runs the weights on CUDA. Python checks the scores and predicted classes. |
| [benchmarks/V04.md](../benchmarks/V04.md) | Reports measured improvements, regressions, accuracy limits and links to all v0.4 samples. |
| [src/onnx/wire.zig](../src/onnx/wire.zig) | Reads protobuf fields inside bounded slices and rejects invalid lengths or tags. |
| [src/onnx/proto.zig](../src/onnx/proto.zig) | Checks the model version, dimensions, data types and supported operator attributes. |
| [src/onnx.zig](../src/onnx.zig) | Turns ONNX names into tensor IDs, checks memory budgets and copies weights into the plan’s expected order. |
| [include/zig_ml.h](../include/zig_ml.h) and [src/c_api.zig](../src/c_api.zig) | Declare and implement the C functions. Each opaque handle owns its CPU or GPU resources. |
| [C caller](../examples/infer.c) and [Zig caller](../examples/infer.zig) | Show which buffers to allocate, when to read the answer and when to release storage. |
| [Demo](../tests/models/demo.onnx), [Gemm](../tests/models/gemm.onnx), [residual](../tests/models/residual.onnx), [dense residual](../tests/models/dense_residual.onnx) and [onnx_validate.py](../benchmarks/onnx_validate.py) | Store four models and reproduce their exports, ONNX Runtime comparisons and C interface measurements. |
| [Deployment guide](DEPLOY.md) and [v0.5 report](../benchmarks/V05.md) | Detail file and interface limits, test results, timings and raw data. |
| [ROADMAP.md](../ROADMAP.md) | Proposed milestones, benchmarks, tests and release decisions. |
| [docs/COMPILER.pdf](COMPILER.pdf) | A printable one-page explanation of the demo and file map. |
| [docs/WALKTHROUGH.md](WALKTHROUGH.md) | This guide connects the source to the calculations and defines the vocabulary. |

With Zig 0.17.1 on the command path, run these commands from the repository root. The [README](../README.md) also gives the local Windows executable path.

```sh
zig build
zig build run
zig build test
zig build bench -Doptimize=fast
```

The first command installs the demo into `zig-out/bin`. The next runs it, the third checks the 34 CPU-only tests, and the last times an optimized executable. The build **target** selects the system and processor. The **optimization mode** controls how aggressively Zig optimizes the generated instructions. Run debug tests as well as optimized tests.

## 7. Check the build before deployment

The [extended queue benchmark](../benchmarks/compare_cuda.py) runs 1,000 groups of 50 calls to estimate the slower end of the GPU latency distribution. It gives both revisions the same [Zig benchmark driver](../src/cuda_bench.zig) and retains each revision's implementation. [test_queue.py](../scripts/test_queue.py) checks that the default shorter sample and incorrect result counts cannot pass as a long run.

| File | Why it matters |
| --- | --- |
| [src/stress.zig](../src/stress.zig) | `Fixture` builds known inputs and exact integer answers. `Case` owns a plan, one ordinary CUDA request and one that replays a graph. `Run` cycles through eight explicit shapes and two `AutoCase` predictions, validates every result and emits progress. `Memory` wraps CUDA allocation calls to catch leaks. |
| [scripts/soak.py](../scripts/soak.py) | Launches the worker, bounds memory growth and records progress. Its verifier rejects incomplete runs. [test_soak.py](../scripts/test_soak.py) checks that corrupt evidence fails. |
| [src/recovery.zig](../src/recovery.zig) | Injects a synchronization fault or destroys a private CUDA context. Both paths check that failed requests block output and reuse. |
| [scripts/recovery.py](../scripts/recovery.py) | Starts fresh CPU and CUDA processes and checks results, exit codes and diagnostics. [test_recovery.py](../scripts/test_recovery.py) rejects incomplete restart and destruction evidence. |
| [scripts/package.py](../scripts/package.py) | Checks the installed library and builds a ZIP with a manifest. [test_package.py](../scripts/test_package.py) checks archive consistency, tamper detection and signing requirements. |
| [scripts/rollback.py](../scripts/rollback.py) | Checks signed packages before running the new version, an isolated CPU worker and the previous installation. [test_rollback.py](../scripts/test_rollback.py) checks policy and failure cases. |
| [src/qualify.zig](../src/qualify.zig) | Builds 22 workloads, computes expected results, times each execution path and records device selection, mode order, workspace usage and tuning decisions. The [balanced diagnostic](QUALIFICATION.md#investigating-timing-order) varies the position of each timed block. |
| [src/cuda/auto.zig](../src/cuda/auto.zig) | Compares CPU and GPU calls on a sample, caches the decision and runs new inputs. A reusable staging buffer holds host data during small CUDA transfers. [Optimization tests](../tests/optimization.zig) check allocation limits, stale results and cleanup on errors. |
| [src/cuda/transfer.zig](../src/cuda/transfer.zig) and [transfer.ptx](../src/cuda/transfer.ptx) | Resolve the GPU addresses of two page-locked staging buffers. Each thread copies one 32-bit word without converting it. A bounds check protects the last partial block. [Replay tests](../tests/replay.zig) exercise changing inputs, cleanup and failed waits. |
| [src/cuda/registration.zig](../src/cuda/registration.zig) | Pins entire pages of existing, disjoint caller buffers under an explicit budget. Repeated host calls can now use captured transfers without an extra CPU copy. |
| [src/cpu_panels.zig](../src/cpu_panels.zig) | Packs the constant weights of an eligible dense layer into panels. Each panel groups adjacent output columns across all input features so the vector loop reads consecutive addresses. `exactHalf` checks whether storage can shrink without rounding. The kernel widens the weights and rechecks inputs before fusing FP32 operations. [CPU tests](../src/root.zig) compare the result exactly with the ordinary kernel and check which graphs must skip packing. |
| [src/cuda/dense128.ptx](../src/cuda/dense128.ptx) | Computes four columns per warp for a fused 128-wide layer through batch 256. For a residual block, three additional GPU instructions locate, load and add the original input after the activation. [Preparation](../src/cuda.zig) packs 16,384 weights into vectors of four. The [product launcher](../src/cuda/gemm.zig) dispatches the kernel on the request stream. [Tests](../tests/dense128.zig) check FP32 accuracy, eligibility and fallback. |
| [src/cuda/tiny.ptx](../src/cuda/tiny.ptx) | Computes a small fused FP32 layer in one block without repacking. [Tests](../tests/tiny.zig) check edge sizes, changed inputs, graph replay and driver fallback. |
| [src/cuda/request.zig](../src/cuda/request.zig) | Owns the stream, events and captured graphs. [Mapped output](CUDA.md#mapped-output-for-small-host-calls) lets a packed kernel write a small result to a pinned buffer. The caller receives it after the wait. |
| [src/cuda/tune.zig](../src/cuda/tune.zig) | Checks each algorithm against the first one. Optional latency tuning measures single-call p95 for the fastest group of candidates. Eligible wide and square products can try [parallel partial dot products](CUDA.md#split-k-for-wide-products) in parallel. [Tests](../tests/optimization.zig) check the time and workspace limits. |
| [benchmarks/qualify.py](../benchmarks/qualify.py) | Launches fresh processes and verifies sample counts, order and performance. The [release check](QUALIFICATION.md#performance-qualification) also requires normal scheduling. [test_qualify.py](../scripts/test_qualify.py) checks the thresholds and rejects missing evidence. |
| [benchmarks/check_streak.py](../benchmarks/check_streak.py) | Verifies that every run in a series independently meets the latency and throughput targets. [Tests](../scripts/test_streak.py) reject copied measurements, changed environments and a failing run hidden by a high average. |
| [benchmarks/review_latency.py](../benchmarks/review_latency.py) | Reconstructs the original 40 latency flags, then identifies persistent and new slowdowns against the same baseline. [Tests](../scripts/test_review_latency.py) cover threshold ties, duplicate blocks and the stricter 75/75 target. |
| [benchmarks/review_seven.py](../benchmarks/review_seven.py) | Rebuilds the seven outstanding checks from nine historical matrices, verifies every limit and reports new repeated flags. [Tests](../scripts/test_review_seven.py) cover threshold ties, changed evidence, environment changes and dispatch misses. |
| [benchmarks/compare_tails.py](../benchmarks/compare_tails.py) | Compares two revisions using three matrices each. It separates elapsed wall time from CUDA event time and flags repeated increases in the median or 95th percentile. It also pools the raw samples across processes so a single slow worker remains visible. [Tests](../scripts/test_compare_tails.py) check the boundaries, grouping and environment rules. |
| [src/cuda/resident.zig](../src/cuda/resident.zig) | Measures CUDA start submission time and hands one launch or a bounded sequence of up to four launches to an unpinned thread after repeated delays. The caller waits for the same final event. [Tests](../tests/replay.zig) count launches, verify changed inputs and check worker shutdown after errors. |
| [benchmarks/resident_tails.py](../benchmarks/resident_tails.py) | Reports 256 × 2048 wall and CUDA event p95 by worker, including counts and runs of consecutive slow calls. Optional checks enforce per-worker p95 and pooled p99 limits. [Tests](../scripts/test_resident_tails.py) check strict per-run limits, threshold equality, per-worker boundaries and duplicate evidence. |
| [benchmarks/width_tails.py](../benchmarks/width_tails.py) | Checks the 4 × 128 host median and 256 × 128 resident p95 against fixed limits. [Tests](../scripts/test_width_tails.py) cover equality, missing evidence, duplicate samples and failures in a confirmation series. |
| [benchmarks/auto_tails.py](../benchmarks/auto_tails.py) | Applies the same release and evidence checks to automatic p95 at 1 × 512 and 64 × 128. [Tests](../scripts/test_auto_tails.py) exercise the two limits. |
| [src/auto_pairs.zig](../src/auto_pairs.zig) | Alternates full and compact CPU predictions on identical data. [Analysis](../benchmarks/auto_pairs.py) pairs blocks before comparing latency. [Tests](../scripts/test_auto_pairs.py) check the evidence. |
| [src/replay_pairs.zig](../src/replay_pairs.zig) | Alternates ordinary CUDA dispatch and graph replay on the same model. With `--dense128` it compares the packed and cuBLASLt kernels with replay enabled for both. With `--residual128` it isolates the fused shortcut. `--width128` compares mapped output and large-batch packed replay against the earlier paths. `--latency` compares cuBLASLt tuning policies. `--split-k` isolates the additional four-way candidate. `--tails` measures the new workspace and handoff policy. `--submission` compares local and adaptive submission of the same tuned model. `--queue` compares single and grouped graph submission. The [summary](../benchmarks/replay_pairs.py) checks the order and reports which implementation was faster. [Tests](../scripts/test_replay_pairs.py) reject missing or mismatched blocks. See the [paired procedure](QUALIFICATION.md#paired-dispatch-checks). |
| [.github/workflows/gpu.yml](../.github/workflows/gpu.yml) | Runs nightly smoke tests, recovery, manual endurance and optional performance checks on [trusted GPU runners](GPU_CI.md). [.github/actionlint.yaml](../.github/actionlint.yaml) declares the custom label for workflow validation. |
| [Qualification guide](QUALIFICATION.md) and [v1.0 development report](../benchmarks/V10.md) | Explain the test procedure, measured results and remaining release requirements. |
| [Packaging guide](PACKAGING.md) and [notices](NOTICES.md) | Cover verification, rollback and the dependencies included in each archive. |

## Reading Zig

These are the main idioms used here. The [Zig 0.17.1 language reference](https://ziglang.org/documentation/0.17.1/) has complete syntax and semantics.

| Notation | Meaning in this code |
| --- | --- |
| `//!`, `///`, `//` | Module documentation, documentation for the following declaration, and an ordinary comment. |
| `const`, `var`, `pub`, `fn` | A binding that cannot be reassigned, a mutable variable, a visible declaration and a function. |
| `@import`, `std`, `std.process.Init` | Load a module, name the Zig standard library, and receive process services such as clocks and console I/O. |
| `struct`, `union(enum)`, `.{}`, `.relu` | A record of fields, a tagged choice, a value whose type is inferred here, and the ReLU tag. |
| `comptime`, `type`, `inline for` | Require a value during compilation, represent a type as a value, and expand a loop into specialized copies. |
| `usize`, `bool`, `f32`, `f64`, `void` | Unsigned machine-sized integer, true/false, 32-bit float, 64-bit float and no payload. |
| `[N]T`, `[_]T`, `[]const T` | Fixed-length array, array with inferred length, and a read-only slice carrying a pointer and length. |
| `&x`, `*T`, `*const T`, `p.*` | Take an address, hold a pointer, hold a pointer through which writes are forbidden, and access the pointed-to value. |
| `a[i..][0..n]`, `0..n` | Start at index `i` and take the next `n` elements. The upper endpoint is excluded. |
| `undefined`, `_` | Storage whose initial contents cannot be relied on, and an intentionally unused value. Fill storage before reading it. |
| `for`, `while`, `switch`, `if` | Iterate over values, repeat while a condition holds, select an operator case, or choose between alternatives. The names between vertical bars capture values or indices. |
| `%`, `+=`, `++`, `orelse` | Remainder, add and assign, concatenate sequences, and choose a fallback when an optional value is missing. |
| `!T`, `try`, `catch`, `error.Name` | Return a result or an error, propagate failure, handle failure, and identify a specific failure. |
| `@compileError`, `@errorName` | Stop the build with an explanation and convert an error into its name. |
| `@Vector`, `@splat`, `@max` | Create a vector type, repeat a value in every lane, and choose the larger value per lane or scalar. |
| `@as`, `@floatFromInt`, `@sizeOf`, `@TypeOf` | Specify a type, convert integer to float, find a type's byte size, and ask for a value's type. |
| `@divTrunc`, `{d}`, `{d:.4}` | Divide and discard the fractional part, print a decimal, and show four digits after the decimal point. |
| `test`, `expectEqual`, `expectEqualSlices`, `expectError` | Declare a test and check a value, a sequence of values or an expected failure. |

## Roadmap glossary

These terms cover the graph implementation and proposed work. The CPU path is always available. The optional [CUDA backend](CUDA.md) runs on NVIDIA GPUs.

| Term | Plain meaning |
| --- | --- |
| Frontend, IR, backend | The frontend reads a model. An intermediate representation (IR) describes its operations and data dependencies. The backend chooses how a particular processor executes them. |
| ID, producer, consumer, dependency | An identifier names a value. A producer creates it and a consumer reads it. The consumer depends on the producer finishing first. A cycle would make a step depend on itself. |
| Scheduler, lifetime, residual block | A scheduler orders work. A lifetime spans the period a value must remain available. A residual block adds an earlier input back into a later result, extending its lifetime. |
| GPU, host, device, resident | A graphics processing unit runs many operations in parallel. Host means the CPU side and system memory. Device means the GPU side. Resident data is already in the memory where it will be used. |
| Calibration, dispatch, cache hit | Time a representative input, choose where to run a graph, then reuse the saved choice when its key matches. |
| BLAS, SGEMM | Basic Linear Algebra Subprograms define common math routines. SGEMM multiplies single-precision matrices. |
| Logit, accuracy, agreement, RMS | A logit is a score before conversion to probability. Accuracy counts correct labels. Agreement counts matching predictions. Root mean square (RMS) is the square root of the mean of squared values. |
| CUDA, toolkit, driver, compute capability | CUDA is NVIDIA's GPU programming platform. Its toolkit contains development tools and libraries. The driver communicates with the GPU. Compute capability identifies a generation of hardware features. |
| GEMM, cuBLASLt, epilogue | General matrix multiplication can scale and combine a product with another matrix. cuBLASLt is NVIDIA's configurable matrix library. An epilogue is the final operation applied before output is written, such as bias and ReLU. |
| Warp, lane, shuffle | A warp is a group of 32 NVIDIA GPU threads. A lane is one thread’s position in that group. A shuffle lets lanes exchange register values so they can combine partial sums. |
| Layout, stride, column-major | Layout describes memory order. A stride is the distance between successive entries along an axis. Column-major storage puts consecutive entries of each column together. |
| Stream, event, synchronization | A stream orders GPU work. An event marks a point in that work. Synchronizing waits until required work is complete. This matters because a launch may return before the calculation ends. |
| CUDA Graphs, PTX | CUDA Graphs record work and dependencies for replay. Parallel Thread Execution (PTX) is NVIDIA's virtual instruction language, which a driver can translate for the actual GPU. |
| Workspace, tiling, packing, threads | Workspace is temporary memory for an algorithm. Tiling divides work into small blocks. Packing rearranges values for efficient reads. Threads are execution paths that can run in parallel. |
| Profiling, tuning, dispatch, fallback | Profiling locates time or memory costs. Tuning compares implementations. Dispatch selects one. A fallback is a supported alternative when the preferred implementation is unavailable. |
| FP32, FP16, BF16, accumulation | Floating-point formats with 32 or 16 bits. BF16 trades precision for a wider range than FP16. Accumulation means adding products into a running sum, potentially at higher precision. |
| Tolerance, cancellation, NaN, infinity, signed zero | Tolerance bounds allowed numerical error. Cancellation occurs when opposite values nearly erase each other. Floating point also represents invalid numeric results (NaN), infinities and positive or negative zero. |
| Latency, throughput, median, p95, p99 | Latency measures time to complete a request. Throughput counts work per second. The median divides ordered samples in half. The 95th and 99th percentiles show how slow the upper tail gets. |
| Cold, warm, end-to-end, crossover | Cold includes initial setup. Warm reuses prepared resources. End-to-end covers the whole request through completed output. The crossover is where one implementation becomes faster than another. |
| Seed, fixture, held-out case, regression | A seed reproduces random inputs. A fixture is a saved test example. A held-out case checks a choice on data excluded from tuning. A regression is a decline from earlier behavior or speed. |
| Protobuf, field, varint | Protocol Buffers encode a message as numbered fields. A variable-length integer uses additional bytes for larger numbers. |
| Initializer, transpose, broadcast | An initializer stores constant values. Transposition swaps rows and columns. Broadcasting reuses a value across positions, such as a bias for each row. |
| ABI, shared library, handle | An application binary interface defines the calling and data conventions between compiled programs. A shared library exports functions. A handle refers to the private resources they manage. |
| ONNX, operator version, runtime | Open Neural Network Exchange is a model format. An operator version fixes the meaning of an operation. A runtime executes a model. ONNX Runtime is a separate implementation for comparison. |
| C interface, artifact, rollback | A C interface lets other languages call compiled Zig functions using shared calling rules. An artifact is a built or packaged output. Rollback restores a known working version. |
| Soak test, checkpoint, watchdog | A soak test repeats work for an extended period. A checkpoint records progress. A watchdog stops a worker that fails to respond in time. |
| Pinned buffer, high-water mark | A pinned buffer remains in physical memory during transfers. A high-water mark is the highest memory use recorded so far. |
| CPU affinity, process priority | Affinity specifies which logical processors a worker can run on. Priority affects when the operating system schedules it. Pinning host memory for CUDA leaves both settings unchanged. |
| Context, worker, supervisor | A CUDA context holds state for GPU work. A worker is the process doing inference. A supervisor starts and checks workers. |
| Calibration, held-out input, direct control | Calibration measures candidate paths during model setup. A held-out input stays outside those trials. A direct control calls the same GPU library operation without the graph dispatcher. |
| Private context, process replacement | A private context owns GPU resources belonging to one worker. Replacing the process starts a clean worker with new handles. |
| Manifest, checksum, signature | A manifest lists the packaged files. A checksum identifies their contents. A signature lets a verifier with a trusted key confirm the signer approved the checksum. |
| ROCm, Vulkan compute | AMD's GPU computing platform and a cross-vendor API that can run parallel computations. Both are possible later targets. |
| Dynamic batch, convolution, attention, quantization | A variable number of inputs, a sliding weighted filter, a method for combining information according to relevance, and the use of a smaller set of numeric values to represent model data. |
