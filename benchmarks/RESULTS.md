# v0.1 · Numerical checks and CPU performance

**December 16, 2026** · [Measured revision](https://github.com/AIndian/zig-ml-compiler/commit/f80e390) · [Raw measurements](v0.1-linux.json) · [Roadmap](../ROADMAP.md)

For one fused dense layer, the native Zig build took **11.692 µs** per batch at the median, compared with **23.815 µs** for the OxCaml implementation. At an equal eight-lane SIMD width, Zig took **16.371 µs**. Across five processes, the median ranges did not overlap. The CPU math in [cpu.zig](../src/cpu.zig) is unchanged in this milestone. This establishes a baseline for future work.

## One shared workload

The task is a dense neural network layer. Multiply a batch of 16 rows with 128 features by a 128 × 128 matrix, add 128 column biases, and apply ReLU. Each batch produces 2,048 FP32 values. Both implementations fuse those operations, reuse the buffers, and execute on a single CPU thread. Neither calls BLAS. Every final output matched an independent integer calculation exactly.

| Implementation | SIMD lanes | Median (µs) | p95 (µs) | p99 (µs) | Examples/s | Median time saved vs OxCaml |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zig native | 16 | 11.692 | 13.947 | 37.682 | 1,254,175 | 50.9% |
| Zig x86-64-v3 | 8 | 16.371 | 27.031 | 60.374 | 882,573 | 31.3% |
| OxCaml 5.4.0-ox9 | 8 | 23.815 | 36.159 | 74.141 | 629,025 | Baseline |

Times above are microseconds per batch. Lower is better. The median splits the samples in half. The p95 and p99 values show the slower end of the distribution. Examples per second equals 16 divided by the arithmetic mean time in seconds. This is the rate for sequential calls with data already in RAM.

**What is being compared?** [OxCaml](https://oxcaml.org/) is Jane Street’s optimizing OCaml compiler. This project is a specialized ML compiler that uses Zig to generate native code. The [OxCaml benchmark](ox_dense.ml) is a hand-written implementation created for this experiment. Jane Street did not supply or tune this kernel. We measured inference, so these numbers cannot rank language compilers, build speed, or arbitrary neural networks.

| Property | Zig ML compiler | OxCaml implementation |
| --- | --- | --- |
| How the computation is described | Static sequence of matrix multiplication, bias and ReLU | A manually fused loop for the same fixed dimensions |
| Optimization | The planner combines operators. Zig specializes dimensions and vector width. | [Flambda 2](https://github.com/oxcaml/oxcaml) optimizes a native program using explicit AVX2 vector primitives. |
| Data representation | Row-major arrays of 32-bit floats | Packed row-major bytes and unboxed eight-lane float vectors |
| Allocation | Caller provides input, parameters, scratch and output | Buffers allocated before measurement and reused across calls |
| Timing | Zig awake clock around the call | [Monotonic clock bridge](clock.c) around the call. Its other symbols abort if vector primitives fail to lower. All arithmetic is OCaml. |

The native Zig build can use 16 FP32 lanes on this processor. The `x86_64_v3` build restricts Zig to eight, matching the vector width used in OxCaml. That second comparison still leaves differences in generated loops, bounds assumptions, clock overhead, register allocation and runtime behavior. The measurements isolate neither a single optimization nor a compiler-wide effect.

## Additional native Zig workloads

Dimensions are `M × K × N`, where `[M,K]` multiplies `[K,N]`. The two extra shapes check overhead on a small rectangular case and leftover columns on a larger case. Only the shared 16 × 128 × 128 layer has an OxCaml counterpart.

| Shape | Median (ns) | p95 (ns) | p99 (ns) | Verified outputs per process |
| --- | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 40 | 50 | 50 | 21 |
| 17 × 127 × 131 | 8,196 | 9,869 | 22,453 | 2,227 |

On the tiny case, clock overhead is significant. The median of 500 timed groups of 128 calls was **22.625 ns per call** for both Zig builds. Use this estimate for sustained tiny calls. The individual measurements above include per-call timing overhead. The irregular case was faster than the 16 × 128 × 128 case despite more arithmetic. Profile generated code and memory access patterns before drawing a conclusion about why.

## Correctness

| Check | Evidence |
| --- | --- |
| Local tests | All 10 test blocks passed on Windows x64 and Ubuntu 24.04 under WSL2, in debug and optimized builds. The original seven tests are unchanged. [GitHub Actions](https://github.com/AIndian/zig-ml-compiler/actions/runs/49867888634) also passed on Windows and Ubuntu. |
| Demo | Five operations produced two kernels, 24 bytes of scratch and predictions `[7.5, -2.5]`. |
| [Rectangular fixture](../tests/reference.zig#L46) | Checked 21 hand-computed elements before and after ReLU, 42 comparisons in total. Reversing the seven distinct biases is detected in both modes. |
| [Differential testing](../tests/reference.zig#L96) | 1,200 seeded examples across four widths and three graph variants. Every fifth input forces a cancelling pair. An independent interpreter performs separate passes in FP64. The finite-value tolerance is `1e-5 + 1e-4 × abs(reference)` per element. |
| [Invalid dimensions](../src/plan.zig#L112) | 128 seeded trials each rejected two zero-dimension shapes and a mismatched matrix product, for 384 rejections. |
| Failure replay | In a separate working copy, adding 1 to the first checked value produced `ReferenceMismatch` and a file with seed 101000, width 1, variant 1 and element 0. The fault is absent from this repository. |

The numerical generator uses a fresh seed per case. For a width `n`, an operator count `v` and case index `i`, the seed is `100000 × n + 1000 × v + i`. Run `zig build test` on the same revision with Zig 0.17.1 to replay the sequence. The first random mismatch is printed and written to `reference-failure.txt`. Non-finite input semantics, arbitrary branching and GPU arithmetic remain outside this test set.

## Measurement protocol

- **Machine.** AMD Ryzen 7 9800X3D. Ubuntu 24.04 under WSL2 on the same Windows desktop. Each measured executable was pinned to logical CPU 4. Host scheduling, background load, processor frequency and temperature were uncontrolled. These measurements cover CPU execution only.
- **Software.** Zig 0.17.1 with `-Doptimize=fast`, plus [OxCaml 5.4.0-ox9](https://github.com/oxcaml/oxcaml/releases/tag/5.4.0-ox9) with Flambda 2, `-O3`, beta extensions and AVX2. The [collector](collect.py) records the exact commands and OS. Compiler builds ran before applying CPU affinity.
- **Inputs.** Starting at index zero, `x[i] = (i % 31 − 15) / 16` and `params[i] = (i % 17 − 8) / 64`. The final N parameters are biases. The collector computes each output independently with integer numerators over 1,024 and checks the FP32 bits. The shared checksum is `228.2138671875`. It is a secondary check.
- **Sampling.** Five fresh processes per executable, rotating execution order. Each shape gets one separately timed first call, 20 warmups and 1,000 individual observations. The archive contains 35,000 single-call samples across seven implementation/shape combinations. No outliers were removed. Each table row pools 5,000 samples, with nearest-rank p95 and p99. Each process verifies the final output after timing.
- **Scope.** Model preparation times cover initialization of numeric data. They exclude compilation, process startup, and creation of the buffer containers. The first call follows initialization. Warm samples exclude printing and validation. The earlier Windows smoke benchmark measured a whole loop with fewer clock reads, so a change from that historical number cannot be attributed to this patch.

### Setup and variability on the shared workload

| Implementation | Build (s) | Median data preparation (µs) | Median first call (µs) | Range of process medians (µs) | Max peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zig native | 11.987 | 30.729 | 12.444 | 11.672–12.143 | 932 |
| Zig x86-64-v3 | 12.923 | 28.133 | 19.297 | 15.780–16.492 | 944 |
| OxCaml | 4.150 | 37.331 | 24.667 | 23.524–24.456 | 5,048 |

Build wall times cover one invocation per configuration in a fresh directory, with shared compiler caches allowed. The Zig build includes the build system, JSON writer and three different shapes. OxCaml builds one shape and the clock bridge. The peak resident set is GNU time’s process-wide high-water mark, including runtime and reporting. The shared layer itself uses 82,432 bytes of numeric buffers and zero scratch bytes. CPU-only execution allocates no device memory.

## Reproduce

The Zig tests and smoke benchmark need only Zig 0.17.1. Run from the repository root.

```sh
zig fmt --check build.zig build.zig.zon src tests
zig build test --summary all
zig build test -Doptimize=fast --summary all
zig build run
zig build bench -Doptimize=fast
zig build bench -Doptimize=fast -- --samples
```

The final command writes three newline-delimited JSON objects. To archive repeated runs, use Linux with Git, Python 3, GNU time and Zig on the command path. Choose an available logical CPU. For the optional cross-compiler run, also install [OxCaml](https://oxcaml.org/get-oxcaml/) with `ocamlopt`, `stdlib_stable` and a working C compiler. The comparison uses x86-64 AVX2. Use the release above for matching intrinsics.

```sh
python3 benchmarks/collect.py benchmarks/v0.1-linux.json --summarize
python3 benchmarks/collect.py /tmp/zig-only.json --cpu 4
python3 benchmarks/collect.py /tmp/comparison.json --cpu 4 --oxcaml
```

The collector requires committed benchmark and compiler sources so its revision identifies the code. It rejects a wrong output or missing samples. Each JSON run contains raw nanoseconds, shape, lane count, placement, warmup count, peak process memory and a count of verified elements. Input values are deterministic. The collector omits the output arrays after validating them.

## Next experiment

Repeat the comparison across a batch-size sweep and several hidden widths on a quiet dedicated system. Compare packed and unpacked weights, amortize packing over different request counts and profile cache misses. Use the same reference cases as the first acceptance test for CUDA, measuring copies separately from device execution.
