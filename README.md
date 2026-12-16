# zig-ml-compiler

A small ahead-of-time compiler for dense neural networks, written in Zig.
Describe the model in Zig and supply weights and inputs at runtime. The compiler
checks shapes, fuses operations, and plans temporary storage at compile time.
Zig generates the native CPU code.

## Project guides

- [One-page overview (PDF)](docs/COMPILER.pdf) traces both predictions and maps the source files.
- [Code walkthrough and glossary](docs/WALKTHROUGH.md) explains the Zig syntax, memory layout, tests and benchmark.
- [Production roadmap](ROADMAP.md) sets out the CPU and GPU performance targets, CUDA implementation plan and release criteria.
- [v0.1 test and benchmark report](benchmarks/RESULTS.md) compares the generated CPU kernel with an independent OxCaml implementation and links the raw measurements.

## Run the example

Use [Zig 0.17.1](https://ziglang.org/download/#release-0.17.1). The project
has no third-party dependencies.

```sh
zig build run
zig build test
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

## How the compiler works

- [Planning](src/plan.zig) validates the shape of every matrix product and
  bias. It combines each matrix product with its optional bias and ReLU.
  Consecutive ReLUs collapse into one.
- [Code generation](src/root.zig) specializes each kernel call at compile
  time. Consecutive intermediate tensors occupy opposite ends of one scratch
  buffer, so storage can be reused as soon as a layer finishes.
- [CPU execution](src/cpu.zig) processes columns in SIMD groups and handles
  remaining columns with a scalar loop. Each kernel stores its result after
  applying the fused operations. Inference requires no heap allocation.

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

The current scope is a linear chain of static, two-dimensional `f32` layers.
Branching graphs, model-file import, training, and GPU execution are outside
this first version.
