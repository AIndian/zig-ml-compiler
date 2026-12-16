# How the Zig ML compiler works

[One-page PDF](COMPILER.pdf) · [Roadmap](../ROADMAP.md) · [Zig notation](#reading-zig) · [Roadmap glossary](#roadmap-glossary)

Start with [the example](../src/main.zig). It takes two rows of numbers and predicts **7.5** for the first and **−2.5** for the second. This guide traces every operation, then explains how the compiler avoids storing unnecessary results. Source ranges refer to [the v0.1 implementation](https://github.com/AIndian/zig-ml-compiler/tree/f80e390).

## What gets compiled?

**Machine learning (ML)** uses parameters learned from data to make predictions. A **model** specifies the calculations and parameters. **Training** adjusts those parameters. **Inference** uses fixed parameters on new inputs. This repository demonstrates inference with hand-picked parameters, so you can check it with pencil and paper.

A **compiler** translates a description into something a machine can execute. Here you express the model with Zig data structures. During the build, `ml.compile` checks that description and returns a new Zig type with a specialized `run` function. Zig builds the function into native machine instructions. This is **ahead-of-time (AOT)** compilation. You can change the input and weight values at runtime. Changing dimensions or operators requires rebuilding.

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

[`src/plan.zig`](../src/plan.zig) describes what each operation means and decides what work must actually run. An **operator** is a requested calculation. A **graph** records how results feed later calculations. This graph is a chain with exactly one next consumer for each intermediate. **Lowering** converts the higher-level operations into a simpler list of executable steps.

| Source | What it does | Why it matters |
| --- | --- | --- |
| [4–13](../src/plan.zig#L4-L13) · `Shape.elements` | Rejects zero dimensions, checks multiplication and computes rows × columns. | A wrapped size could make a buffer too small. |
| [16–20](../src/plan.zig#L16-L20) · `Op` | A tagged union holds exactly one choice. `matmul` carries a weight shape, `bias` a width, `relu` no data. | The tag tells the planner how to interpret each entry. |
| [22–37](../src/plan.zig#L22-L37) · `Kernel` and `Plan` | Each kernel stores the inner width `k`, output width `n`, parameter offset and two flags. A plan reserves at most one slot per operator and tracks occupied slots and buffer sizes. | A **kernel** is one computation routine. An **offset** is its starting index. Flags say which optional steps it includes. |
| [40–43](../src/plan.zig#L40-L43) · `checkedLen` | Rejects element counts above the largest addressable byte count divided by four. | An element count might fit in an integer even if its byte count overflows. |
| [45–71](../src/plan.zig#L45-L71) · `lower` and `.matmul` | Starts at the input shape. Requires the incoming width to equal the weight row count. Records the current parameter position, reserves the weights, updates scratch and advances the shape. | Matrix multiplication needs matching inner dimensions. Each output row has the weight matrix's column count. |
| [72–79](../src/plan.zig#L72-L79) · `.bias` | Checks for an immediately preceding product, verifies the bias width, sets a flag and reserves parameters. | Adding a bias after ReLU can change the answer. For example, `ReLU(−2) + 1 = 1` while `ReLU(−2 + 1) = 0`. |
| [80–88](../src/plan.zig#L80-L88) · `.relu` and return | Marks the most recent kernel and rejects a missing product or empty graph. | ReLU is **idempotent**, meaning a second application gives the same result. One flag covers repeated applications. |

**Fusion** combines operations into a single kernel. The first kernel performs the product, bias and activation before writing the hidden result. The second computes the final product and bias. This saves separate reads and writes for each step.

The plan starts the first matrix at index 0 and its bias at 6. The second matrix starts at 9 and its bias at 12. A shape error, empty dimension, invalid operator order or size overflow stops compilation through `@compileError`. The compiler checks lengths, but the caller still has to pack values in the correct order.

## 3. Generate the calls and reuse memory

[`src/root.zig`](../src/root.zig) is the public entry point. A **module** is a named unit of Zig code. Its **API**, or application programming interface, is what another program can call.

1. [Lines 1–14](../src/root.zig#L1-L14) import the standard library, planner and CPU code, expose `Shape` and `Op`, and call `lower`. `compile` returns a type, which lets the caller refer to `Model.run` and its buffer sizes.
2. [Lines 15–21](../src/root.zig#L15-L21) publish `kernel_count`, `output_shape`, `input_len`, `output_len`, `param_len` and `scratch_len`. All lengths count elements. Array lengths in the function signature let Zig reject a caller's wrong-sized array.
3. [Lines 23–26](../src/root.zig#L23-L26) implement `temp`. Even intermediate indices start at offset zero. Odd indices end at the end of scratch. A value is **live** until its last reader finishes. The planner reserves enough space for the largest neighboring pair of live intermediates.
4. [Lines 28–47](../src/root.zig#L28-L47) use `inline for` to generate one call per planned layer. The first reads the original input. The last writes the final output. Other calls use `temp`. The weight and optional bias ranges point directly into `params`. With bias disabled the argument is `void`, so no bias buffer is needed.

**Example of reuse.** For intermediate sizes 3, 1 and 2, the largest adjacent pair is `3 + 1 = 4`. The first occupies indices 0–2, the second occupies 3, and the third reuses 0–1. A single-layer model uses zero scratch. A branch that needs the first result again would invalidate this rule. That is why the [roadmap](../ROADMAP.md) introduces last-use analysis before supporting branches.

**Caller rule.** Scratch and output must each occupy memory separate from the input, parameters and each other. If two references point to overlapping storage, they **alias**. A write can then destroy values still needed by the computation.

## 4. Execute a layer on the CPU

[`src/cpu.zig`](../src/cpu.zig) contains the numerical routine. A **CPU** is the central processing unit. **SIMD** means single instruction, multiple data. It can perform the same arithmetic on several numbers together. Each position in a vector is called a **lane**. A **scalar** is one number.

- [Lines 1–18](../src/cpu.zig#L1-L18) choose a suggested vector width for the compilation target, with a fallback of four. `m` is the number of input rows, `k` the number of features being summed and `n` the output width. `[m,k] × [k,n]` produces `[m,n]`. `full_cols = n − n % lanes` counts columns covered by complete vectors.
- [Lines 20–33](../src/cpu.zig#L20-L33) select an input row and output row. Each step repeats one input value across all lanes, loads neighboring weights from row `p` and accumulates products. Each lane computes one output column. Bias and ReLU run before a single store. Consecutive weights sit next to each other in memory.
- [Lines 35–43](../src/cpu.zig#L35-L43) handle the **tail**, any columns left after full vectors. With four lanes and eleven outputs, two groups cover eight columns and three scalar steps finish the row. The small demo may use only this scalar loop.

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
| [plan.zig 90](../src/plan.zig#L90) | Empty dimensions, incompatible shapes or oversized buffers escaped validation. |
| [plan.zig 102](../src/plan.zig#L102) | The planner accepted an empty graph, a missing product, repeated bias or bias after ReLU. |
| [root.zig 49](../src/root.zig#L49) | A single fused layer consumed scratch, mishandled duplicate ReLU or produced the wrong values. |
| [root.zig 64](../src/root.zig#L64) | Alternating buffers, parameter offsets or a second call using the same scratch produced stale results. |
| [root.zig 86](../src/root.zig#L86) | A wider layer late in a two-row network needed more live storage than planned. |
| [cpu.zig 45](../src/cpu.zig#L45) | A narrow, full-vector or mixed-width product differed from simple scalar loops for one of four bias/activation combinations. |
| [cpu.zig 76](../src/cpu.zig#L76) | Adding bias too early lost it during cancellation. In `f32`, adding 1 to `10²⁰` can round away. Summing `10²⁰` and `−10²⁰` first preserves the later bias of 1. |
| [plan.zig 112](../src/plan.zig#L112) | The compiler missed an empty dimension or incompatible inner width across 128 seeded trials. |
| [reference.zig 46](../tests/reference.zig#L46) | A hand-computed 3×5×7 layer was wrong, or its first output failed to expose deliberately reversed bias. |
| [reference.zig 96](../tests/reference.zig#L96) | The compiled result diverged from independent, unfused 64-bit calculations on a generated graph. |

The [reference interpreter](../tests/reference.zig#L6-L39) alternates two arrays and executes one operator at a time. It consumes the parameter stream directly so a planner offset error does not propagate into the expected answer. [The comparison](../tests/reference.zig#L41-L44) allows a small absolute error near zero and a relative error that grows with the expected magnitude. [The generator](../tests/reference.zig#L80-L95) uses a repeatable seed and records any numerical mismatch in `reference-failure.txt`.

## 6. Build and repository files

| File | Why it exists |
| --- | --- |
| [build.zig](../build.zig) | Zig's build instructions. Lines 1–10 select the target machine and optimization setting and expose `ml`. Lines 12–23 run the compiler tests and independent reference tests. Lines 25–35 create and install `ml-demo`. Lines 37–49 create `ml-bench`, pass arguments through and optionally install the binary. Both programs import the same module. |
| [build.zig.zon](../build.zig.zon) | Package metadata in Zig Object Notation. It sets the name, version `0.0.1`, minimum Zig version, stable package identity (fingerprint) and included paths. The package list controls Zig distribution, independently of what Git tracks. |
| [.zigversion](../.zigversion) | Records `0.17.1` for developers and version managers. It does not install Zig. |
| [.gitignore](../.gitignore) | Keeps the two possible local compiler cache directories, `zig-out/` build products and the local `.tools/` installation out of Git. A cache stores reusable results to speed up later builds. |
| [.gitattributes](../.gitattributes) | Git detects text and uses LF (line feed) endings. This reduces Windows and Linux line-ending differences. |
| [tests/reference.zig](../tests/reference.zig) | The correctness oracle, a slower independent calculation used to check the optimized math. |
| [.github/workflows/zig.yml](../.github/workflows/zig.yml) | Continuous integration runs formatting checks, tests, the demo and a smoke benchmark on Windows and Linux. |
| [benchmarks/collect.py](../benchmarks/collect.py) | A Linux driver that builds executables, rotates process order, records memory and checks FP32 results against exact integer arithmetic. |
| [benchmarks/ox_dense.ml](../benchmarks/ox_dense.ml) | An independent eight-lane OxCaml implementation of the 16×128×128 case for comparison. |
| [benchmarks/clock.c](../benchmarks/clock.c) | Exposes the monotonic system clock to OxCaml and aborts if a required SIMD instruction fails to lower. |
| [benchmarks/RESULTS.md](../benchmarks/RESULTS.md) and [raw JSON](../benchmarks/v0.1-linux.json) | Describe the experiment and preserve each timing observation for analysis. |
| [README.md](../README.md) | Quick start, model declaration and current scope. |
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

The first command installs the demo into `zig-out/bin`. The next runs it, the third checks the ten test blocks, and the last times an optimized executable. The build **target** selects the system and processor. The **optimization mode** controls how aggressively Zig optimizes the generated instructions. Run debug tests as well as optimized tests.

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

The following terms describe proposed work. The current implementation executes on the CPU.

| Term | Plain meaning |
| --- | --- |
| Frontend, IR, backend | The frontend reads a model. An intermediate representation (IR) describes its operations and data dependencies. The backend chooses how a particular processor executes them. |
| ID, producer, consumer, dependency | An identifier names a value. A producer creates it and a consumer reads it. The consumer depends on the producer finishing first. A cycle would make a step depend on itself. |
| Scheduler, lifetime, residual block | A scheduler orders work. A lifetime spans the period a value must remain available. A residual block adds an earlier input back into a later result, extending its lifetime. |
| GPU, host, device, resident | A graphics processing unit runs many operations in parallel. Host means the CPU side and system memory. Device means the GPU side. Resident data is already in the memory where it will be used. |
| CUDA, toolkit, driver, compute capability | CUDA is NVIDIA's GPU programming platform. Its toolkit contains development tools and libraries. The driver communicates with the GPU. Compute capability identifies a generation of hardware features. |
| GEMM, cuBLASLt, epilogue | General matrix multiplication can scale and combine a product with another matrix. cuBLASLt is NVIDIA's configurable matrix library. An epilogue is the final operation applied before output is written, such as bias and ReLU. |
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
| ONNX, operator version, runtime | Open Neural Network Exchange is a model format. An operator version fixes the meaning of an operation. A runtime executes a model. ONNX Runtime is a separate implementation for comparison. |
| C interface, artifact, rollback | A C interface lets other languages call compiled Zig functions using shared calling rules. An artifact is a built or packaged output. Rollback restores a known working version. |
| ROCm, Vulkan compute | AMD's GPU computing platform and a cross-vendor API that can run parallel computations. Both are possible later targets. |
| Dynamic batch, convolution, attention, quantization | A variable number of inputs, a sliding weighted filter, a method for combining information according to relevance, and the use of a smaller set of numeric values to represent model data. |
