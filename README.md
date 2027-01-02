# zig-ml-compiler

A Zig compiler for dense neural networks on CPUs and NVIDIA GPUs. The v1.0
development build tests 22 workloads, exercises private CUDA context loss,
and verifies signed packages during rollback.

**Production release is on hold.** The [January confirmation](benchmarks/SEVEN_CONFIRM.md)
scored **75/75 in three consecutive runs** under normal scheduling on a
Ryzen 7 9800X3D and RTX 5090. All 45 shape checks and six GPU throughput
checks passed. The same compiler code scored 74/75, 71/75 and 72/75 in
the [December runs](benchmarks/SEVEN.md).

Two of seven GPU latency targets passed every run and two passed intermittently.
Resident p95 at 16 × 128, 16 × 2048 and 64 × 2048 exceeded its limit every
time. The GPU and automatic dispatch scan found 13 other repeated
regressions. This build passed a 60-second stress test and both recovery
tests. The [24-hour endurance run](benchmarks/AUTO95.md#full-day-validation)
with 2.063 billion verified predictions covers an earlier build.

The compiler imports fixed-shape ONNX models and exposes a versioned C interface.
The Zig API also supports measured device selection, cuBLASLt
tuning, CUDA Graph replay and FP16 products.
Branching graphs, residual connections and multiple outputs work on both devices.
Compile a fixed model ahead of time or prepare a plan from runtime dimensions.
Both paths use the same shape checks, fusion rules and memory planner.

## Project guides

- [One-page overview (PDF)](docs/COMPILER.pdf) traces both predictions and maps the source files.
- [Code walkthrough and glossary](docs/WALKTHROUGH.md) explains the Zig syntax, memory layout, tests and benchmark.
- [Production roadmap](ROADMAP.md) sets out the CPU and GPU performance targets, CUDA implementation plan and release criteria.
- [CUDA guide](docs/CUDA.md) explains GPU setup, memory ownership, execution and profiling.
- [Deployment guide](docs/DEPLOY.md) covers supported ONNX files, resource limits, C ABI v1 and Zig usage.
- [Qualification guide](docs/QUALIFICATION.md) covers the test matrix, full-day stress test, memory limits and worker restart.
- [Packaging and rollback](docs/PACKAGING.md) explains archive creation, signing, verification and restoring an earlier build.
- [GPU p95 and normal scheduling](benchmarks/POOLED_P95.md) covers residual fusion, latency tuning, queued replay and all nine new CPU and GPU runs.
- [Resident GPU latency](benchmarks/RESIDENT.md) reports the 256 × 2048 split-K experiment, six qualification runs and the remaining release risks.
- [January confirmation](benchmarks/SEVEN_CONFIRM.md) reports the three 75/75 runs and pairs slow calls with CUDA event timings.
- [December GPU checks](benchmarks/SEVEN.md) compares both candidates with the previous build and a same-day control.
- [Latency review](benchmarks/FORTY.md) tracks all 40 original flags, new regressions and each build’s dispatch score.
- [Automatic dispatch and endurance](benchmarks/AUTO95.md) covers both CPU p95 targets, paired timings and the full comparison across 22 workloads.
- [Width-128 host and resident latency](benchmarks/NARROW.md) reports mapped output, packed replay, paired results and all six qualification runs.
- [Worker p95 and pooled p99](benchmarks/TAIL99.md) compares the two submission policies and lists each worker, dispatch miss and regression.
- [CUDA event submission](benchmarks/EVENTS.md) covers the helper thread, paired measurements and six runs against the strict 69.08 µs target.
- [Width-128 benchmarks](benchmarks/WIDTH128.md) compare the packed kernel with cuBLASLt and report the three consecutive qualification runs.
- [GPU tail latency](benchmarks/GPU_TAILS.md) compares CUDA Graph replay with the [previous series](benchmarks/CONSISTENCY.md) and includes paired dispatch measurements.
- [Repeated latency qualification](benchmarks/CONSISTENCY.md) compares three consecutive CPU and GPU runs with the [earlier measurements](benchmarks/LATENCY.md).
- [Release performance matrix](benchmarks/MATRIX.md) measures CPU and GPU inference, automatic selection and tuned cuBLASLt throughput.
- [CUDA recovery drills](docs/RECOVERY.md) cover simulated faults, real private-context destruction and process replacement.
- [GPU runner setup](docs/GPU_CI.md) explains scheduled tests and manual full-day and performance checks on Windows and Linux.
- [v1.0 development results](benchmarks/V10.md) compare CPU and GPU performance with v0.5 and the CPU fixture built with Jane Street OxCaml.
- [v0.5 results and raw samples](benchmarks/V05.md) compare v0.4 and OxCaml and verify both backends against ONNX Runtime.
- [v0.4 results and raw samples](benchmarks/V04.md) compare v0.3, Jane Street OxCaml, OpenBLAS, CPU/GPU selection, replay and FP16 accuracy.
- [v0.3 measurements](benchmarks/V03.md) compare CPU and GPU latency, transfer costs, v0.2 and OxCaml.
- [v0.2 measurements](benchmarks/V02.md) compare v0.1 and OxCaml on the same CPU, and measure the new residual paths.
- [v0.1 test and benchmark report](benchmarks/RESULTS.md) compares the generated CPU kernel with an independent OxCaml implementation and links the raw measurements.

## Run the example

Use [Zig 0.17.1](https://ziglang.org/download/#release-0.17.1). The project
has no third-party dependencies for CPU inference.

```sh
zig build run
zig build test
zig build plan
zig build bench -Doptimize=fast
```

On Windows, if you unpacked Zig into the ignored `.tools` directory, you can
use `.\.tools\zig-x86_64-windows-0.17.1\zig.exe` in place of `zig`.

The [example](src/main.zig) projects two input rows through a hidden layer
with three features, then computes one prediction per row.

```text
5 operations -> 2 CPU kernels, 24 scratch bytes
Predictions: [7.5, -2.5]
```

## Load a model from disk

The [included ONNX demo](tests/models/demo.onnx) stores the same weights
as the Zig example. Build a shared library and run the Zig and C callers.

```sh
zig build deploy -Doptimize=fast
./zig-out/bin/infer-zig tests/models/demo.onnx
./zig-out/bin/infer tests/models/demo.onnx
```

For CUDA, rebuild with `-Dcuda=true` and pass `--cuda` to the C caller.
Windows executable names end in `.exe`. The importer accepts a
[fixed FP32 subset](docs/DEPLOY.md#supported-files) of ONNX IR 9, opset 13.
Running the examples needs no Python or ONNX Runtime installation.

## Define a model

```zig
const ml = @import("ml");

const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
    .{ .matmul = .{ .rows = 2, .cols = 3 } },
    .{ .bias = 3 },
    .relu,
    .{ .matmul = .{ .rows = 3, .cols = 1 } },
    .{ .bias = 1 },
});
```

Call `Model.run(&input, &params, &scratch, &output)` with flat, row-major
`f32` arrays. Their lengths in elements are `Model.input_len`,
`Model.param_len`, `Model.scratch_len`, and `Model.output_len`. Pack each
weight matrix followed by its optional per-column bias in declaration order.
Keep scratch and output separate from each other and both read-only arrays.

## Compile a residual graph

The input is tensor 0. Each node produces the next numbered tensor. This
example returns `ReLU(XW + b) + X`. The skip connection reads the original
input even after the matrix product has finished.

```zig
const graph: ml.Graph = .{
    .input = .{ .rows = 2, .cols = 2 },
    .nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = .{ .rows = 2, .cols = 2 } } },
        .{ .bias = .{ .src = 1, .width = 2 } },
        .{ .relu = 2 },
        .{ .add = .{ .lhs = 3, .rhs = 0 } },
    },
    .outputs = &.{4},
};
const Residual = ml.compileGraph(graph, .{});
```

Inside a function returning `!void`, both paths can use the same buffers.

```zig
const x = [_]f32{ 1, 2, -3, 4 };
const params = [_]f32{ 2, -1, -1, 1, 1, -2 };
var scratch: [Residual.scratch_len]f32 = undefined;
var y: [Residual.output_len]f32 = undefined;
Residual.run(&x, &params, &scratch, &y);
const plan = try ml.GraphPlan(8).init(graph, .{});
try plan.run(&x, &params, &scratch, &y);
// Both produce [2, 2, -3, 9].
```

`GraphPlan(8)` reserves space for up to eight nodes. Each call to `init`
can take different dimensions, operators and dependencies within that limit.
For an unknown shape, use the prepared plan's length fields to size buffers.
Pass `.{ .optimize = false }` to retain every declared operation.
Run `zig build plan` to see both schedules and a fork with a shared product.

## Run the same model on NVIDIA CUDA

The CPU build needs only Zig. Use `-Dcuda=true` for the optional backend.
The CUDA build loads libraries at runtime. Execution needs a CUDA 13 driver,
the CUDA runtime, cuBLASLt and an NVIDIA GPU with compute capability 7.5
or later. See the [CUDA guide](docs/CUDA.md) for library paths, diagnostics,
request lifetimes and profiling.

```sh
zig build cuda-check -Dcuda=true
zig build test -Dcuda=true
zig build cuda-run -Dcuda=true
zig build cuda-bench -Dcuda=true -Doptimize=fast
```

The first command compiles everything needed for CUDA without opening a device.
The next three need a GPU. The [demo](src/cuda_demo.zig) returns the same
`[7.5, -2.5]` predictions. The [benchmark](src/cuda_bench.zig) emits JSON
for CPU, GPU with resident data, GPU including transfers, and queued work.

To run the residual example above on the GPU, add this inside the same
function. Prepare once and reuse the request for subsequent inputs.

```zig
var api = try ml.cuda.Api.open();
defer api.close();
var diagnostic: ml.cuda.Diagnostic = .{};
var gpu = try ml.cuda.prepare(&api, Residual.plan, &params, .{}, &diagnostic);
defer gpu.deinit();
var request = try gpu.request(&diagnostic);
defer request.deinit();
try request.run(&x, &y);
```

Pass a runtime `plan` in place of `Residual.plan` to use a graph built from
runtime dimensions. An explicit GPU request reports errors to the caller.
The CPU entry points keep their original behavior.

For fixed models with host inputs, [automatic selection](docs/CUDA.md#choosing-a-device)
can time both paths during setup. For repeated work on resident data, try
[CUDA Graph replay](docs/CUDA.md#replaying-a-request). Use FP32 by default.
Check accuracy on your own data before enabling FP16. On our RTX 5090, the
two-layer demo took 18.9 µs per resident call and 14.3 µs with replay.
Those figures exclude upload, capture and download.

## How the compiler works

- [Graph verification](src/ir.zig) checks references and dimensions, rejects
  cycles and schedules producers before their consumers.
- [Planning](src/plan.zig) removes unused operations, combines a product
  with bias or ReLU only when safe, and assigns temporary memory through
  each value's last read. Chains retain the two-ended scratch shortcut.
- [CPU dispatch](src/backend.zig) specializes fixed plans or walks a prepared
  plan at runtime. Parameters follow declaration order, including unused
  nodes. Outputs are concatenated in the requested order.
- [CPU execution](src/cpu.zig) reuses weights across rows. Small batches
  process several vectors of columns at once. A final loop handles any
  remaining vector and scalar columns.
  Each kernel stores its result after applying the fused operations.
  CPU inference requires no heap allocation.

The [benchmark](src/bench.zig) warms up a single fused layer, then reports
mean time per batch of 16 inputs over 1,000 runs and a checksum. For individual
timings on three matrix sizes, run `zig build bench -Doptimize=fast -- --samples`.
It emits one JSON object per shape, including the final output. The
[Linux collector](benchmarks/collect.py) adds revision, build and memory
measurements, and checks every output element. Only the optional comparison
needs OxCaml. The compiler and its tests still need just Zig.

The [reference tests](tests/reference.zig) run 1,200 seeded cases against
independent 64-bit arithmetic. A mismatch prints the seed and saves the
first failing value in `reference-failure.txt`. Run `zig build test` on the
same revision and toolchain to repeat that sequence.

The [graph tests](tests/graph.zig) check four execution modes against an
independent interpreter. The [schedule tests](tests/schedule.zig) check invalid
graphs and memory safety. Run `zig build graph-bench -Doptimize=fast` to time
the new residual graph.

Both backends accept one two-dimensional, row-major `f32` input.
Matrix multiplication uses parameter weights. Add requires equal shapes.
Training and dynamic input shapes are outside the current inference API.
The [roadmap](ROADMAP.md) describes the remaining work for a qualified release.
