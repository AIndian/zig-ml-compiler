# Automatic dispatch latency and endurance

December 28–29, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/48e5fe589c3319e5513ee342e0bc06c1dae34ab4) · [Previous build](NARROW.md) · [Qualification procedure](../docs/QUALIFICATION.md)

**Both automatic p95 regressions cleared.** All three runs scored **75/75** under normal scheduling. The pooled 1 × 512 p95 fell from 7.20 to **3.90 µs** and 64 × 128 from 11.30 to **7.00 µs**. Each worker met both limits. The full comparison still flags 40 other measurements for review. Keep production release on hold.

The [follow-up latency review](FORTY.md) tracks each of those 40 measurements across four builds and checks for new regressions. The full-day result below applies to the source identified above.

## What changed

Both shapes chose the CPU in all 30 workers of the [previous six runs](NARROW.md). Each request reads a matrix of constant weights. At 1 × 512, the prepared copy occupied 1 MiB. At 64 × 128 it occupied 64 KiB and the kernel revisited each panel for successive groups of eight rows.

The new [CPU kernel](../src/cpu_panels.zig) can halve those copies to 512 KiB and 32 KiB. On this host, all the benchmark weights qualify for lossless binary16 storage. Arbitrary trained FP32 weights may not. A single ineligible weight keeps the original precision and layout options. The [selector](../src/cuda/auto.zig) checks the actual format on cache hits and rebuilds the CPU copy from the current caller’s weights. The default 1 MiB budget and the time-based device choice stay in place.

Arithmetic stays in FP32. The kernel checks every input for exact representation before using a fused multiply-add. Where that test fails, the kernel rounds each multiply and add separately. A [cancellation test](../src/root.zig) detects an incorrect fusion on the last input lane. [CUDA tests](../tests/optimization.zig) cover changed weights, cache invalidation, opt-out, allocation limits and cleanup. See [CPU preparation](../docs/CUDA.md) for eligibility and memory policy.

## Automatic p95 under normal scheduling

The reference is the median p95 of the three [earlier confirmation runs](TAIL99.md), before either regression. Adding the roadmap’s 10% allowance to 4.80 and 8.80 µs gives the fixed **5.28 and 9.68 µs** limits. Prior runs 4–6 below are the later [width-128 confirmation](NARROW.md) that exposed the regressions. Each row pools 5,000 calls per shape for a single run or 15,000 per series. All times are wall µs per call. Over counts individual calls above the limit. The test applies to the 95th percentile of each run.

| Series or run | 1 × 512 median | p95 | p99 | Over 5.28 µs | 64 × 128 median | p95 | p99 | Over 9.68 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior 4 | 4.70 | 7.30 | 8.00 | 854 | 7.90 | 10.30 | 10.60 | 698 |
| Prior 5 | 4.80 | 7.10 | 7.60 | 1,608 | 7.90 | 10.00 | 10.80 | 395 |
| Prior 6 | 4.70 | 7.10 | 7.50 | 1,083 | 8.00 | 12.40 | 13.10 | 1,583 |
| Prior pooled | 4.70 | 7.20 | 7.80 | 3,545 | 7.90 | 11.30 | 12.70 | 2,676 |
| Run 1 | 3.60 | 3.80 | 4.60 | 17 | 6.70 | 6.80 | 7.40 | 23 |
| Run 2 | 3.60 | 3.80 | 4.50 | 16 | 6.70 | 6.80 | 10.70 | 57 |
| Run 3 | 3.60 | 3.90 | 4.70 | 21 | 6.70 | 7.20 | 8.70 | 23 |
| New pooled | 3.60 | 3.90 | 4.60 | 54 | 6.70 | 7.00 | 8.70 | 103 |

Compared with the previous three runs, pooled p95 improved 45.8% at 1 × 512 and 38.1% at 64 × 128. Every worker selected a compact CPU panel for these shapes. Their individual p95 values ranged from 3.1 to 4.4 µs and 6.8 to 8.2 µs respectively. The [strict check](auto_tails.py) passed in all three matrices. Individual calls can still exceed the limits.

## Paired comparison

Five separate processes each calibrated the [two runners](../src/auto_pairs.zig), reopened them from their own decision caches and alternated 20 pairs of timing blocks per shape. Each block used identical inputs, 20 warmups, 1,000 timed predictions and an output check. The control set `compact_weights = false` on the same build. Both runners had to select CPU. Pooled columns use all 100,000 calls per side. Wins and median changes compare adjacent blocks. The elapsed time includes the check on the current input.

| Shape | Metric | Full µs | Compact µs | Compact wins | Median paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 512 | Median | 4.80 | 3.00 | 100/100 | −37.5% |
| 1 × 512 | p95 | 5.20 | 3.90 | 99/100 | −38.0% |
| 1 × 512 | p99 | 8.10 | 5.20 | 99/100 | −46.6% |
| 64 × 128 | Median | 7.00 | 7.10 | 1/100 | +1.4% |
| 64 × 128 | p95 | 7.10 | 7.30 | 12/100 | +2.8% |
| 64 × 128 | p99 | 9.80 | 8.00 | 58/100 | −7.3% |

**The evidence for 1 × 512 is stronger.** Its paired p95 fell 25%. At 64 × 128 both controls were already within the limit in this session. The compact path cost 0.20 µs at p95 and saved 1.80 µs at p99. The separate machine runs cannot isolate the effect of changes in background load. A repeat on an isolated host with representative weights and inputs is still needed.

Raw pairs [1](v1.0-auto95-pairs1.jsonl), [2](v1.0-auto95-pairs2.jsonl), [3](v1.0-auto95-pairs3.jsonl), [4](v1.0-auto95-pairs4.jsonl) and [5](v1.0-auto95-pairs5.jsonl).

## CPU and GPU qualification

Windows 11 build 26300, Ryzen 7 9800X3D, RTX 5090, driver 621.47 and Zig 0.17.1 in fast mode. Every run used five independent processes at normal priority with access to all 16 logical CPUs. Each measured 22 workloads, 20 warmups and 1,000 calls per mode. The 15 workers timed 1,560,000 calls and checked 1,154,402,520 output values at block boundaries. The maximum process working set was 962,564,096 bytes and maximum explicit device use was 201,347,072 bytes. The endurance worker started only after the latency series finished.

GPU columns show resident throughput relative to tuned direct cuBLASLt. Each must reach 90%. Setup is median calibration time across the sweep, excluded from warm calls. The largest individual setup cost was 633.69 ms.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Prior 4](v1.0-narrow-confirm1.json) | 74/75 | 15/15 | 104.05% | 100.13% | 55.56 | Pass |
| [Prior 5](v1.0-narrow-confirm2.json) | 73/75 | 15/15 | 104.23% | 100.23% | 55.67 | Pass |
| [Prior 6](v1.0-narrow-confirm3.json) | 72/75 | 15/15 | 103.00% | 100.35% | 55.99 | Pass |
| [Dispatch 1](v1.0-auto95-1.json) | 75/75 | 15/15 | 104.68% | 100.15% | 56.40 | Pass |
| [Dispatch 2](v1.0-auto95-2.json) | 75/75 | 15/15 | 103.20% | 100.19% | 56.52 | Pass |
| [Dispatch 3](v1.0-auto95-3.json) | 75/75 | 15/15 | 103.28% | 100.56% | 55.80 | Pass |

The [repeatability check](check_streak.py) passed on the same revision and host. The previous series had 219/225 trials within 10% of the faster explicit host path. The new series had 225/225 and all 45 shape medians passed. Each trial compares medians, so passing it does not guarantee good tail latency.

### All dispatch shapes

Wall times in µs. Previous auto uses the last three width-128 runs. CPU and host GPU measure explicit calls. Auto measures the selected runner. CPU, direct and staged count the decisions for each shape. Passes count individual trials within 10% of the faster explicit median.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 17.20 | 0.20 | 0.30 | 0.30 | 15 / 0 / 0 | 12/15 | 15/15 |
| 4 | 128 | 0.60 | 0.70 | 17.30 | 0.50 | 0.50 | 0.50 | 15 / 0 / 0 | 14/15 | 15/15 |
| 16 | 128 | 2.00 | 2.50 | 25.50 | 1.70 | 1.80 | 1.80 | 15 / 0 / 0 | 15/15 | 15/15 |
| 64 | 128 | 7.90 | 10.60 | 40.20 | 6.70 | 7.00 | 8.70 | 15 / 0 / 0 | 14/15 | 15/15 |
| 256 | 128 | 27.20 | 28.80 | 120.00 | 27.10 | 29.00 | 34.30 | 15 / 0 / 0 | 14/15 | 15/15 |
| 1 | 512 | 4.70 | 6.50 | 29.40 | 3.60 | 3.90 | 4.60 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 512 | 7.70 | 10.20 | 27.80 | 7.00 | 7.20 | 8.20 | 15 / 0 / 0 | 15/15 | 15/15 |
| 16 | 512 | 21.50 | 29.60 | 43.10 | 23.60 | 46.60 | 83.70 | 0 / 15 / 0 | 15/15 | 15/15 |
| 64 | 512 | 90.60 | 115.50 | 118.95 | 92.85 | 132.20 | 230.30 | 1 / 0 / 14 | 15/15 | 15/15 |
| 256 | 512 | 146.80 | 463.30 | 195.60 | 149.20 | 216.70 | 309.90 | 0 / 0 / 15 | 15/15 | 15/15 |
| 1 | 2048 | 22.50 | 158.70 | 30.60 | 22.50 | 45.00 | 90.30 | 0 / 15 / 0 | 15/15 | 15/15 |
| 4 | 2048 | 27.00 | 173.40 | 37.80 | 29.00 | 46.90 | 77.70 | 0 / 15 / 0 | 15/15 | 15/15 |
| 16 | 2048 | 90.80 | 845.20 | 117.80 | 96.00 | 141.70 | 230.10 | 0 / 0 / 15 | 15/15 | 15/15 |
| 64 | 2048 | 149.10 | 3,143.60 | 200.90 | 153.60 | 220.10 | 325.40 | 0 / 0 / 15 | 15/15 | 15/15 |
| 256 | 2048 | 394.40 | 12,106.95 | 417.10 | 403.30 | 504.10 | 650.80 | 0 / 15 / 0 | 15/15 | 15/15 |

### Other workloads

First CPU and first host are medians of first-call timings. Warm times are in µs per call. Resident inputs and outputs stay on the GPU. Event measures device time. Queued divides the elapsed time of each 50-call group by 50. Throughput uses mean resident wall time.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.80 | 71.40 | 0.02 | 25.30 | 13.20 | 7.84 | 6.82 | 40.30 | 60.00 | 155,165 |
| 17 × 127 × 131 | 6.80 | 146.80 | 4.10 | 28.10 | 16.10 | 10.75 | 8.18 | 42.30 | 69.10 | 756,923 |
| 1024 square | 11,836.70 | 868.20 | 9,268.90 | 651.10 | 53.90 | 48.16 | 44.85 | 56.30 | 186.20 | 18,111,732 |
| 4096 square | 847,282.10 | 11,207.50 | First only | 10,063.80 | 1,746.50 | 1,739.36 | 1,821.26 | 2,251.60 | 2,504.00 | 2,243,426 |
| Demo | 1.60 | 129.00 | 0.01 | 25.90 | 13.90 | 8.19 | 6.95 | 41.30 | 78.90 | 98,044 |
| Three layers | 12.60 | 74.70 | 7.40 | 30.40 | 18.00 | 12.38 | 10.01 | 45.20 | 79.10 | 657,881 |
| Residual | 7.30 | 46.40 | 2.80 | 25.40 | 13.00 | 7.18 | 1.80 | 39.90 | 57.50 | 849,389 |

### Regression review

The [three-run comparison](compare_tails.py) flags a median more than 5% or p95 more than 10% above the median of the three previous per-run values when all three new runs exceed that boundary. The table below lists **40 flags** against the previous confirmation, comprising seven medians and 33 p95s. The seven flagged automatic measurements all selected CUDA. The other 33 are 14 queued, 11 host, seven resident and one direct GPU measurement. These counts cover different metrics on the same workloads.

- The prior fixed limits still held in all three runs. Pooled 4 × 128 host median was 17.3 µs, 256 × 128 resident p95 was 41.9 µs and 256 × 2048 resident p95 was 48.5 µs. All 15 workers stayed below 69.08 µs on the last case. Its pooled p99 was 121.5 µs.
- The largest relative p95 increase by median of runs was 64 × 2048 resident, from 27.9 to 42.6 µs on the wall clock. Median event p95 was nearly unchanged at 21.9 versus 21.7 µs. The pooled event p95 did rise from 22.0 to 35.8 µs. Trace host submission and completion alongside GPU activity to distinguish the delays.
- The 4096-square direct cuBLASLt control also slowed. Its pooled wall p95 rose from 1,993.3 to 2,258.4 µs and event p95 from 1,987.1 to 2,242.4 µs. The CPU panel path does not run in that control. GPU utilization snapshots taken before workers launched ranged from 1% to 43%. They cannot identify competing work during a call. A relative throughput pass can hide a slowdown shared by both GPU paths.
- The older [tail comparison](TAIL99.md) as baseline gives ten flags. Neither requested automatic p95 appears in either comparison. The full set against the immediately previous build follows in µs per call, rounded after comparison.

| Workload | Mode | Metric | Prior 4 | Prior 5 | Prior 6 | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | queued | median | 6.23 | 6.56 | 6.17 | 6.91 | 6.96 | 6.55 |
| 3 × 5 × 7 | queued | p95 | 7.25 | 8.47 | 7.26 | 9.73 | 10.56 | 9.13 |
| 17 × 127 × 131 | queued | p95 | 9.91 | 8.84 | 8.62 | 10.97 | 11.91 | 12.33 |
| 16 × 128 | resident | p95 | 36.40 | 34.60 | 34.30 | 40.10 | 38.80 | 38.50 |
| 64 × 128 | host | median | 34.80 | 36.50 | 36.95 | 40.40 | 40.20 | 39.80 |
| 256 × 128 | host | p95 | 149.60 | 149.00 | 147.70 | 187.40 | 189.00 | 165.80 |
| 4 × 512 | queued | p95 | 9.86 | 9.41 | 9.68 | 11.73 | 10.74 | 12.52 |
| 16 × 512 | queued | p95 | 9.15 | 8.87 | 9.01 | 11.84 | 10.34 | 10.28 |
| 16 × 512 | host | median | 36.35 | 34.00 | 33.40 | 42.75 | 44.30 | 42.70 |
| 16 × 512 | host | p95 | 58.60 | 57.50 | 56.80 | 66.70 | 101.10 | 65.20 |
| 16 × 512 | auto | median | 21.80 | 21.50 | 21.40 | 23.80 | 23.70 | 23.50 |
| 64 × 512 | host | p95 | 147.00 | 149.30 | 149.20 | 177.20 | 175.90 | 194.20 |
| 64 × 512 | queued | p95 | 9.18 | 8.99 | 9.37 | 10.14 | 10.80 | 12.38 |
| 256 × 512 | host | p95 | 217.60 | 222.20 | 217.60 | 263.80 | 261.80 | 272.90 |
| 256 × 512 | auto | p95 | 173.00 | 167.70 | 170.30 | 211.70 | 218.90 | 218.80 |
| 256 × 512 | queued | p95 | 11.38 | 11.49 | 12.04 | 13.09 | 14.77 | 15.94 |
| 1 × 2048 | queued | median | 10.14 | 9.66 | 9.88 | 10.52 | 10.42 | 10.45 |
| 4 × 2048 | resident | p95 | 39.90 | 39.80 | 39.50 | 44.60 | 44.40 | 45.50 |
| 4 × 2048 | queued | p95 | 13.68 | 13.96 | 13.71 | 18.52 | 17.49 | 17.77 |
| 4 × 2048 | auto | median | 26.90 | 27.00 | 27.10 | 29.10 | 28.90 | 29.00 |
| 4 × 2048 | auto | p95 | 30.60 | 33.80 | 31.00 | 48.40 | 46.20 | 45.90 |
| 16 × 2048 | queued | p95 | 14.05 | 15.56 | 15.89 | 17.77 | 18.11 | 17.67 |
| 16 × 2048 | host | p95 | 147.70 | 148.10 | 150.90 | 176.20 | 173.90 | 172.70 |
| 16 × 2048 | auto | p95 | 115.80 | 118.60 | 122.60 | 141.30 | 143.30 | 139.80 |
| 16 × 2048 | resident | p95 | 40.20 | 40.60 | 41.70 | 46.70 | 45.70 | 46.40 |
| 64 × 2048 | host | p95 | 224.40 | 223.00 | 223.50 | 285.80 | 293.40 | 280.60 |
| 64 × 2048 | auto | p95 | 178.80 | 178.90 | 176.70 | 219.40 | 224.30 | 216.40 |
| 64 × 2048 | resident | p95 | 27.90 | 27.50 | 28.80 | 68.30 | 31.60 | 42.60 |
| 256 × 2048 | host | p95 | 457.00 | 453.30 | 450.40 | 546.60 | 506.30 | 506.80 |
| 256 × 2048 | auto | p95 | 434.60 | 433.50 | 436.20 | 513.90 | 503.40 | 493.60 |
| 256 × 2048 | queued | p95 | 41.23 | 41.18 | 41.55 | 48.24 | 45.85 | 48.80 |
| 1024 square | queued | p95 | 48.00 | 48.05 | 47.62 | 54.74 | 55.32 | 55.51 |
| 1024 square | host | p95 | 707.50 | 708.30 | 712.10 | 850.90 | 795.30 | 816.90 |
| 4096 square | direct | p95 | 1,991.60 | 2,014.00 | 1,989.90 | 2,269.00 | 2,254.50 | 2,244.20 |
| 4096 square | host | p95 | 10,430.50 | 10,553.70 | 10,486.10 | 12,448.30 | 12,526.60 | 12,600.40 |
| 4096 square | resident | p95 | 1,989.70 | 2,018.20 | 1,987.10 | 2,273.50 | 2,243.90 | 2,235.30 |
| Demo | queued | p95 | 8.11 | 7.97 | 9.06 | 12.26 | 10.95 | 9.84 |
| Three layers | queued | p95 | 10.89 | 10.89 | 11.37 | 13.59 | 13.81 | 12.10 |
| Residual | resident | median | 11.90 | 12.30 | 11.70 | 13.00 | 13.00 | 13.10 |
| Residual | resident | p95 | 34.20 | 35.70 | 34.50 | 39.50 | 39.90 | 40.30 |

## Correctness, recovery and endurance

- Zig 0.17.1 passed 39 CPU tests and 84 CUDA-enabled tests in both debug and fast mode on Windows. The baseline CPU target passed 39 tests. Formatting and the CUDA compile check passed.
- All 108 Python tests passed separately on Windows and Ubuntu 24.04 under WSL2. New tests cover the [p95 limits](../scripts/test_auto_tails.py), [paired evidence](../scripts/test_auto_pairs.py), [layout metadata](../scripts/test_qualify.py) and [endurance counters](../scripts/test_soak.py).
- Compute Sanitizer reported zero errors and zero leaked bytes across 45 CUDA tests and a three-second stress run. The latter checked 61,353,000 explicit and 2,219,520 automatic outputs.
- Both [simulated loss](v1.0-auto95-simulated.json) and [private CUDA context destruction](v1.0-auto95-recovery.json) isolated the affected request, verified CPU fallback in a new worker and verified recovery on CUDA.
- The [60-second smoke test](v1.0-auto95-smoke.jsonl) passed all six checkpoints and offline verification. It completed 437,920 explicit CPU requests, 875,840 CUDA requests and 109,480 automatic requests. Peak working set grew by 278,528 bytes after warmup.

### Full-day validation

**Passed all 1,440 one-minute checkpoints.** The [worker](../src/stress.zig) ran continuously from 17:26 Mountain time on December 28 to 17:26 on December 29. The [supervisor](../scripts/soak.py) measured 86,400.001 seconds of work after warmup. Offline verification of the [complete log](v1.0-auto95-day.jsonl) confirmed the executable digest, per-shape counts, elapsed time, memory bounds and exit code zero.

| Coverage | Predictions | Output values checked |
| --- | ---: | ---: |
| Eight explicit CPU and CUDA models | 1,904,379,048 | 19,091,399,956,200 |
| Automatic CPU at 1 × 512 and 64 × 128 | 158,698,254 | 690,654,801,408 |
| **Total** | **2,063,077,302** | **19,782,054,757,608** |

Each explicit round included one CPU request and two outstanding CUDA requests, one using graph replay. This produced 634,793,016 explicit CPU and 1,269,586,032 CUDA predictions. Both automatic models selected lossless CPU panels and each ran 79,349,127 times with four rotating inputs. The [endurance protocol](../docs/QUALIFICATION.md#what-runs-for-a-day) uses a below-normal priority worker on Windows. The separate latency runs used normal scheduling.

There were zero output mismatches, crashes or fallbacks. Tracked host and device memory stayed at 7,102,056 and 5,090,008 bytes respectively through all checkpoints. Peak process working set grew by 425,984 bytes (416 KiB) from warmup to 491,413,504 bytes, within the 64 MiB growth budget. Teardown released every tracked host and device allocation.

**Release decision.** Hold production signing pending investigation of the flagged GPU timings on a dedicated machine, final hardware coverage and signing approval. This run covers FP32 inference on one Windows host and one RTX 5090.

## Reproduce the measurements

Use the measured source for new runs. Follow the [qualification procedure](../docs/QUALIFICATION.md) with fresh filenames. Build the diagnostic with `zig build auto-pairs-bin -Dcuda=true -Doptimize=fast` and redirect the output of each of five invocations to separate JSONL files. These commands replay the published evidence from the repository root.

```sh
python -B benchmarks/check_streak.py --revision 48e5fe589c3319e5513ee342e0bc06c1dae34ab4 benchmarks/v1.0-auto95-1.json benchmarks/v1.0-auto95-2.json benchmarks/v1.0-auto95-3.json
python -B benchmarks/auto_tails.py benchmarks/v1.0-auto95-1.json benchmarks/v1.0-auto95-2.json benchmarks/v1.0-auto95-3.json --require-all
python -B benchmarks/auto_pairs.py benchmarks/v1.0-auto95-pairs1.jsonl benchmarks/v1.0-auto95-pairs2.jsonl benchmarks/v1.0-auto95-pairs3.jsonl benchmarks/v1.0-auto95-pairs4.jsonl benchmarks/v1.0-auto95-pairs5.jsonl
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json --after benchmarks/v1.0-auto95-1.json benchmarks/v1.0-auto95-2.json benchmarks/v1.0-auto95-3.json
python -B scripts/soak.py benchmarks/v1.0-auto95-day.jsonl --verify --require-day
```
