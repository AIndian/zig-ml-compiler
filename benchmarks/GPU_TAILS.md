# GPU tail latency with CUDA Graph replay

The [width-128 follow-up](WIDTH128.md) measures a packed FP32 kernel against the three regressions identified here.

December 25, 2026 · [Measured revision](https://github.com/AIndian/zig-ml-compiler/tree/35be8e0) · [Previous results](CONSISTENCY.md) · [Qualification guide](../docs/QUALIFICATION.md#performance-qualification)

**Automatic dispatch passed 74/75, 73/75 and 74/75 trials under normal scheduling.** The total rose from 219/225 to 221/225 (98.2%). Each run passed all 15 shape medians and both large GPU throughput targets. All eight GPU statistics flagged in the previous report improved. For the residual network, the median of the three host GPU p95 values fell from 128.1 to 56.5 µs.

**Production remains on hold.** The [three-run check](check_streak.py) passed 3/3. The separate [regression check](compare_tails.py) found two new queued p95 increases and one host median increase at width 128. The [paired measurements](#paired-dispatch-results) show why attributing every change on a shared GPU to graph replay would be misleading.

## Release checks

Each trial compares the automatic median to the faster of explicit CPU and host GPU in the same process and shape. Passing requires a ratio at or below 1.10 in at least 70 of 75 trials and for at least 14 of 15 shape medians. Each GPU column reports the median of five ratios of mean direct cuBLASLt wall time to mean resident wall time for a square matrix product. Both must reach 90%. Setup is median automatic initialization time on a cache miss.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous 1](v1.0-steady1.json) | 74/75 | 15/15 | 99.34% | 100.65% | 62.06 | Pass |
| [Previous 2](v1.0-steady2.json) | 74/75 | 15/15 | 97.34% | 100.23% | 62.30 | Pass |
| [Previous 3](v1.0-steady3.json) | 71/75 | 15/15 | 95.49% | 100.53% | 62.21 | Pass |
| [Same day baseline](v1.0-tail-before.json) | 73/75 | 15/15 | 100.62% | 100.36% | 62.96 | Pass |
| [Replay dev](v1.0-tail1.json) | 75/75 | 15/15 | 103.88% | 101.63% | 56.40 | Pass |
| [Final 1](v1.0-replay1.json) | 74/75 | 15/15 | 103.06% | 100.12% | 55.81 | Pass |
| [Final 2](v1.0-replay2.json) | 73/75 | 15/15 | 102.95% | 100.30% | 55.94 | Pass |
| [Final 3](v1.0-replay3.json) | 74/75 | 15/15 | 105.92% | 100.34% | 56.30 | Pass |

Only the last three rows count toward the new streak. The [same-day baseline](https://github.com/AIndian/zig-ml-compiler/tree/e238de6) used the previous runtime. The [development run](https://github.com/AIndian/zig-ml-compiler/tree/06b5094) predates the guard against launching a freshly captured graph before real input arrives. Collection stopped before a second development run because the sources had changed. The corrected revision started a new sequence. No completed run was discarded.

- Windows 11 build 26300, Ryzen 7 9800X3D, GeForce RTX 5090 driving a display, driver 621.47, CUDA runtime API 13050, cuBLASLt 130800, Zig 0.17.1 fast mode, FP32.
- All 15 final processes used ordinary Windows priority (class 32) and all 16 logical CPUs (process and system masks 65535). GPU utilization snapshots at process start ranged from 2% to 73%. The prior series ranged from 1% to 34%.
- Each run rotated 22 workloads through five fresh processes. Each timed mode had 20 warmups and 1,000 calls per process. The final series made **1,560,000 timed calls** and verified **1,154,402,520 output elements** at block endings. All numerical checks passed.
- Peak working set reached 961,658,880 bytes. Peak explicit GPU buffers reached 201,347,072 bytes, excluding driver and library state. Median automatic setup fell from 62.21 to 56.00 ms. Maximum setup rose from 627.88 to 644.87 ms.

## What changed

The [request](../src/cuda/request.zig) can record the GPU work once and replay it at fixed device addresses. This reduces repeated host submissions for multi-operation models. The [residual kernel](../src/cuda/pointwise.ptx) also skips modulo indexing when the two tensors have the same length. Broadcast bias still wraps at the column count.

[Automatic dispatch](../src/cuda/auto.zig) enables replay when supported. Staged CUDA can include transfers between the device and a fixed pair of page-locked host buffers in the graph. Its two CPU copies and completion wait still count toward latency. Changing either host address bypasses the captured transfers. Explicit requests opt in with `enableReplay()`. See [usage and lifetimes](../docs/CUDA.md#replaying-a-request).

The [matrix](../src/qualify.zig) keeps the first explicit host GPU request uncaptured and times capture separately. Across 330 preparations, median setup for the resident graph was 54.0 µs, p95 was 251.4 µs and the maximum was 2,612.6 µs. Warm host, resident and queued requests now use replay. Explicit host calls include transfers using the caller's buffers. GPU timing events, synchronization, sample sizes, timing order, the CPU implementation and the direct cuBLASLt control remain in place. The comparison measures the change in execution path.

When a leading path slows during confirmation, the selector can recheck a previously excluded candidate that would now win or tie. The reserve comes from the same 50 ms budget. No final trial needed this second round. A [deterministic clock test](../tests/optimization.zig) covers two stale candidates and checks the sample counts.

## Eight previous regressions

Times are microseconds per call. **Host** includes transfers. **Resident** keeps data on the GPU. **Wall** includes host work and waiting. **Event** measures the interval on the CUDA stream. **p95** is the 95th percentile. For each run, pool the five processes before computing the statistic. Previous, change and event columns compare the medians of three per-run statistics. The same-day baseline is a separate single run.

| Workload | Mode | Wall metric | Previous | Same day | Final 1 | Final 2 | Final 3 | Change | Event before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 | resident | p95 | 63.30 | 61.00 | 40.70 | 41.20 | 56.60 | -34.9% | 38.75 → 34.53 |
| 1 × 512 | host | p95 | 149.30 | 56.20 | 56.30 | 56.20 | 55.50 | -62.4% | 141.82 → 49.92 |
| 4 × 512 | resident | p95 | 60.30 | 44.80 | 45.50 | 45.40 | 44.80 | -24.7% | 39.90 → 39.78 |
| 64 × 2048 | resident | p95 | 77.60 | 43.30 | 48.70 | 41.50 | 59.50 | -37.2% | 52.80 → 23.39 |
| 1024 square | resident | p95 | 107.60 | 98.10 | 57.10 | 57.30 | 57.10 | -46.9% | 93.12 → 51.46 |
| Residual | host | median | 51.90 | 43.10 | 25.90 | 28.00 | 25.90 | -50.1% | 46.18 → 20.32 |
| Residual | host | p95 | 128.10 | 70.00 | 56.50 | 59.40 | 56.50 | -55.9% | 114.43 → 49.95 |
| Residual | resident | p95 | 64.00 | 48.90 | 39.30 | 45.00 | 38.50 | -38.6% | 44.51 → 30.66 |

Some of the apparent recovery preceded this change. At batch 1, width 512, host p95 was already 56.2 µs on the same-day baseline. Batch 64, width 2048 had a 12.5% higher resident p95 than that single baseline. The residual host and resident p95 values both fell about 19% against that baseline. The 1024-square resident p95 fell 41.8%.

## New regressions

Following the [roadmap](../ROADMAP.md#measurement-and-release-criteria), flag a wall median increase above 5% or a p95 increase above 10% when all three new runs exceed the previous reference by that amount. The following table includes all flags for GPU and automatic modes. No automatic mode triggered the rule.

| Workload | Mode | Metric | Prior 1 | Prior 2 | Prior 3 | New 1 | New 2 | New 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 | queued | p95 | 8.30 | 9.27 | 8.90 | 12.75 | 10.72 | 10.05 |
| 16 × 128 | queued | p95 | 8.57 | 8.29 | 10.37 | 15.11 | 10.62 | 10.08 |
| 64 × 128 | host | median | 32.70 | 44.30 | 33.35 | 41.70 | 35.05 | 40.40 |

- Queued p95 rose 20.4% and 24.0%. Event p95 rose from 8.168 to 10.223 µs and 8.355 to 10.512 µs, respectively. Queued wall medians fell 2.4% and 5.6%. Each queued sample is the average of 50 launches, with 100 groups per run.
- At batch 64, width 128, host median rose 21.1% while event median fell from 26.88 to 25.76 µs. The difference warrants tracing host submission and waiting. Automatic selection used CPU in all 15 trials at that shape.
- Against the [older series](LATENCY.md), none of the eight original flags recur. That comparison flags 4096-square resident and direct cuBLASLt p95, up 13.4% and 13.7% respectively. Both paths need review on an isolated GPU. The direct control bypasses replay.

## Paired dispatch results

The [paired worker](../src/replay_pairs.zig) compares the same model and input in one process with two separate requests. In each pair one path runs 20 warmups and 1,000 calls, then the other does the same. The order alternates. Each row pools 20 blocks per path. The last column counts pairs in which replay had the lower wall statistic. These [240,000 additional calls](v1.0-replay-pairs.jsonl) are diagnostic and do not affect the release score.

| Workload | Mode | Statistic | Ordinary µs | Replay µs | Lower with replay |
| --- | --- | --- | ---: | ---: | ---: |
| 1 × 128 | Queued | p95 | 13.184 | 10.458 | 15/20 |
| 16 × 128 | Queued | p95 | 11.964 | 12.792 | 10/20 |
| 64 × 128 | Host | Median | 35.350 | 37.700 | 11/20 |
| 64 × 128 | Host | p95 | 66.000 | 82.300 | 13/20 |
| 64 × 2048 | Resident | p95 | 50.400 | 43.300 | 12/20 |
| Residual | Host | p95 | 66.500 | 59.800 | 19/20 |
| Residual | Resident | p95 | 48.700 | 40.100 | 20/20 |

Residual replay was consistently faster here. The width-128 results were mixed. At batch 64, more pairs favored replay even though the pooled host median and p95 were higher. Pooling all samples and counting wins by block answer different questions. These observations do not establish a stable benefit at that shape. Keep the three width-128 flags open.

## Automatic dispatch and CPU results

Each row uses a batch of M inputs and a square weight matrix of width K. Times in µs pool all three runs per revision. This differs from taking the median of three percentiles above. Time columns show medians unless labeled p95 or p99. Decisions and passes use each process separately. Direct means CUDA with caller buffers, and staged means CUDA with page-locked staging.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 31.10 | 0.30 | 0.40 | 0.40 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 128 | 0.60 | 0.70 | 26.70 | 0.60 | 0.70 | 0.80 | 15 / 0 / 0 | 15/15 | 15/15 |
| 16 | 128 | 2.00 | 2.40 | 33.40 | 2.10 | 2.40 | 2.50 | 15 / 0 / 0 | 15/15 | 15/15 |
| 64 | 128 | 8.20 | 10.20 | 39.80 | 8.00 | 9.80 | 12.80 | 15 / 0 / 0 | 15/15 | 14/15 |
| 256 | 128 | 27.50 | 28.70 | 118.30 | 27.60 | 34.10 | 36.80 | 15 / 0 / 0 | 15/15 | 15/15 |
| 1 | 512 | 4.60 | 6.60 | 26.10 | 4.70 | 5.40 | 6.30 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 512 | 8.20 | 7.60 | 27.60 | 7.80 | 8.60 | 10.80 | 15 / 0 / 0 | 14/15 | 14/15 |
| 16 | 512 | 28.50 | 28.70 | 32.30 | 21.50 | 44.70 | 92.30 | 1 / 14 / 0 | 13/15 | 15/15 |
| 64 | 512 | 93.60 | 115.30 | 117.30 | 90.90 | 145.20 | 244.00 | 1 / 1 / 13 | 15/15 | 15/15 |
| 256 | 512 | 146.50 | 462.20 | 194.60 | 148.00 | 221.70 | 327.60 | 0 / 0 / 15 | 15/15 | 15/15 |
| 1 | 2048 | 23.60 | 158.60 | 30.10 | 22.50 | 63.20 | 134.80 | 0 / 15 / 0 | 13/15 | 14/15 |
| 4 | 2048 | 30.80 | 173.60 | 35.90 | 27.10 | 75.30 | 149.50 | 0 / 15 / 0 | 14/15 | 14/15 |
| 16 | 2048 | 96.90 | 851.20 | 119.50 | 91.00 | 157.90 | 273.00 | 0 / 0 / 15 | 15/15 | 15/15 |
| 64 | 2048 | 149.40 | 3,184.80 | 197.90 | 151.30 | 239.20 | 351.30 | 0 / 0 / 15 | 15/15 | 15/15 |
| 256 | 2048 | 397.20 | 12,091.75 | 424.60 | 399.70 | 519.80 | 679.00 | 0 / 15 / 0 | 15/15 | 15/15 |

The final series selected CPU 107 times, direct CUDA 60 times and staged CUDA 58 times. At batch 16, width 512, passes improved from 13/15 to 15/15. At batch 1, width 2048, pooled automatic p95 fell from 68.6 to 63.2 µs. Four trials missed the limit. Excess below is relative to the faster explicit path.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 512 | CPU | 7.60 | 27.20 | 8.40 | 10.5% |
| 2 | 2 | 64 | 128 | CPU | 10.50 | 35.60 | 11.60 | 10.5% |
| 2 | 5 | 4 | 2048 | direct | 173.30 | 38.80 | 66.05 | 70.2% |
| 3 | 5 | 1 | 2048 | direct | 158.40 | 30.70 | 58.70 | 91.2% |

All four chose the faster device. Both CPU misses exceeded the limit by about half a percentage point. The two direct CUDA misses were larger. In run 2 the selector measured 27.2 µs during confirmation before the held-out median reached 66.05 µs. In run 3 the corresponding values were 22.4 and 58.7 µs. Both misses occurred in the fifth worker on different shapes. Retain the outliers and inspect a timeline under controlled load before changing the selector.

## Other workloads

First CPU and first host GPU calls are separate from sustained medians. The 4096-square CPU product runs once per process for correctness and a first-call time. Event and queued columns refer to resident GPU work. Latencies are in µs. Throughput divides rows per call by mean resident wall time in seconds.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.80 | 94.90 | 0.02 | 25.20 | 12.90 | 7.01 | 6.40 | 38.30 | 82.40 | 157,723 |
| 17 × 127 × 131 | 6.70 | 98.40 | 4.00 | 27.10 | 15.70 | 10.72 | 7.95 | 43.70 | 88.70 | 754,170 |
| 1024 square | 11,468.90 | 914.40 | 9,286.60 | 646.40 | 54.10 | 49.31 | 43.39 | 57.10 | 262.30 | 17,659,496 |
| 4096 square | 840,815.20 | 11,333.40 | First only | 10,046.95 | 1,788.30 | 1,774.08 | 1,879.46 | 2,392.50 | 2,690.90 | 2,163,028 |
| Demo | 2.90 | 132.60 | 0.01 | 27.20 | 13.60 | 8.51 | 6.87 | 41.90 | 90.70 | 96,843 |
| Three layers | 12.10 | 84.60 | 7.30 | 28.80 | 17.50 | 12.61 | 9.90 | 45.20 | 98.50 | 660,014 |
| Residual | 5.80 | 59.70 | 2.70 | 26.90 | 13.90 | 8.61 | 7.07 | 40.50 | 74.20 | 788,342 |

## Verification and remaining work

The [diagnostics and stress update](https://github.com/AIndian/zig-ml-compiler/tree/cef0450) exposed the matrix fixture to the paired worker and changed the stress workload. It left the timed matrix and inference runtime unchanged. The [calibration regression test](https://github.com/AIndian/zig-ml-compiler/commit/b5d5e6f) followed separately.

- Windows passed **66/66 CUDA-enabled** and **36/36 CPU-only** Zig tests in debug and fast modes from a fresh cache. A fast CPU build targeting the baseline instruction set passed 36/36. Windows and Ubuntu 24.04 under WSL2 each passed 46/46 Python tests.
- Compute Sanitizer reported zero errors and zero leaked bytes for all 30 CUDA integration tests and a three-second mixed-stream stress run.
- The [60-second stress test](v1.0-replay-smoke.jsonl) verified 355,495 CPU, 355,495 ordinary CUDA and 355,495 replay requests across six checkpoints. It checked 14,894,956,104 output elements, reported zero fallbacks and ended with zero tracked bytes outstanding. Peak working set grew by 122,880 bytes after warmup. This worker uses explicit placement and runs separately from the normal-priority latency trials.
- [Simulated loss](v1.0-replay-simulated.json) and [destruction of a drained private CUDA context](v1.0-replay-recovery.json) both confirmed failed-request isolation, CPU fallback and successful GPU restart.

Before release, investigate the flagged timings and large misses on dedicated hardware, repeat the three-run check and complete a continuous 24-hour run on the candidate. The [prior full-day run](V10.md#full-day-stress-test) covered another build. Physical or in-flight device loss and approved production signing also remain open.

## Reproduce

Use the [qualification guide](../docs/QUALIFICATION.md#performance-qualification) to collect fresh matrices and the [paired procedure](../docs/QUALIFICATION.md#paired-dispatch-checks) for the diagnostic. From the repository root, verify these files with the commands below. The streak check should pass. The comparison deliberately returns exit code 1 with `--enforce` because three regressions remain.

```sh
python -B benchmarks/check_streak.py --revision 35be8e0323e1f657d76578ef792e77893a7679a8 benchmarks/v1.0-replay1.json benchmarks/v1.0-replay2.json benchmarks/v1.0-replay3.json
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-steady1.json benchmarks/v1.0-steady2.json benchmarks/v1.0-steady3.json --after benchmarks/v1.0-replay1.json benchmarks/v1.0-replay2.json benchmarks/v1.0-replay3.json --enforce
python -B benchmarks/replay_pairs.py benchmarks/v1.0-replay-pairs.jsonl
python -B scripts/soak.py benchmarks/v1.0-replay-smoke.jsonl --verify
```
