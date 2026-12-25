# Repeated latency qualification

The [December 25 follow-up](GPU_TAILS.md) revisits the eight GPU regressions in this report and measures graph replay.

December 24, 2026 · [Tested source](https://github.com/AIndian/zig-ml-compiler/tree/64552cb) · [Previous measurements](LATENCY.md) · [Procedure](../docs/QUALIFICATION.md#performance-qualification)

**All three consecutive runs passed under normal scheduling.** The new build scored **74/75, 74/75 and 71/75**, up from 70/75, 69/75 and 74/75. That brings the total from 213/225 to 219/225 (97.3%). All 15 shape medians passed in each run. Resident GPU throughput ranged from 95.49% to 100.65% of direct tuned cuBLASLt.

The improvement was concentrated at width 128, where 75/75 trials passed compared with 65/75 before. Across the other widths, misses increased from two to six. With one trial of margin in the last run, these results establish repeatability on this desktop for this series only. **Production release remains on hold** pending investigation of GPU tail latency and the remaining qualification work.

## Release checks

The [repeatability check](check_streak.py) requires at least three complete runs. Each run must pass independently. A trial is one shape in one process. The median wall time of the automatic API must be at most 1.10 times the lower of the explicit CPU and host GPU medians in the same trial. There is no absolute allowance for very short calls.

- Each run needs at least 70 of 75 trials and 14 of 15 shapes. A shape passes if the median of its five trial ratios is at most 1.10.
- For each large square product the resident path needs at least 90% of direct tuned cuBLASLt throughput. The two GPU columns below show the median of five ratios of mean direct wall time to mean resident wall time.
- The three runs must use the same commit, build settings and recorded environment under normal scheduling. The audit rejects restricted CPU availability, raised priority, balanced timing, duplicate JSON keys and repeated sets of trial samples. It cannot verify whether the operator omitted files. The [GPU workflow](../.github/workflows/gpu.yml) therefore collects all three in sequence before scoring them together.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous 1](v1.0-latency-final1.json) | 70/75 | 15/15 | 100.08% | 100.32% | 64.07 | Pass |
| [Previous 2](v1.0-latency-final2.json) | 69/75 | 14/15 | 99.64% | 100.32% | 63.30 | Hold |
| [Previous 3](v1.0-latency-final3.json) | 74/75 | 15/15 | 99.14% | 100.54% | 62.86 | Pass |
| [Steady 1](v1.0-steady1.json) | 74/75 | 15/15 | 99.34% | 100.65% | 62.06 | Pass |
| [Steady 2](v1.0-steady2.json) | 74/75 | 15/15 | 97.34% | 100.23% | 62.30 | Pass |
| [Steady 3](v1.0-steady3.json) | 71/75 | 15/15 | 95.49% | 100.53% | 62.21 | Pass |

Both builds used Zig 0.17.1 in fast mode on Windows 11 build 26300 with a Ryzen 7 9800X3D and a GeForce RTX 5090 (driver 621.47, runtime API 13050, cuBLASLt 130800). All 15 new processes launched at normal priority (class 32) with process and system masks of 65535, giving each access to all 16 logical CPUs. No affinity change or priority adjustment was applied.

The [timing code](../src/qualify.zig) and [explicit CPU kernel](../src/cpu.zig) are unchanged. Each run rotates 22 workloads across five processes. Each mode uses 20 warmups and 1,000 measured calls per process. The new series recorded **1,560,000 timed calls** and verified 1,154,402,520 output elements at block endings. All numerical checks passed. Automatic inference uses a cached decision calibrated on a separate input. Its GPU path skips timing events but waits for completion and includes both transfers. The explicit GPU control uses the caller's buffers and records timing events.

## What changed

The [previous series](LATENCY.md) missed 12 trials. The selector had chosen the faster device in all 12. Ten misses were at width 128. Timing the selector for longer would still leave the same CPU computation to perform.

The [new CPU kernel](../src/cpu_panels.zig) groups the weights for adjacent output columns into a **panel**. In the original layout, the CPU steps past the other columns before reading the next input feature. The prepared layout stores these reads consecutively. The compiler keeps the original order of additions, scaling, bias and ReLU. The [automatic runner](../src/cuda/auto.zig) checks for exact agreement with the original CPU implementation before calibration. It measures and executes the same prepared path.

Packing is limited to fixed models with one dense operation, optional fused operations, complete tiles and more than one panel. It uses at most 1 MiB by default. Bias stays in the original parameter buffer. Set `cpu_pack_limit` to zero to disable the extra allocation. A CPU cache hit rebuilds panels from the current weights. A GPU cache hit skips packing. The cache holds decisions, never weight pointers. See [memory and ownership](../docs/CUDA.md#choosing-a-device).

In each new run, calibration packed 20 matrices of 65,536 bytes and 25 of 1,048,576 bytes. The other 30 used the ordinary CPU kernel. Batch 1 at width 128 already fits one panel on this CPU, and width 2048 exceeds the default limit. Median setup on a cache miss, including calibration and packing, measured 62.21 ms compared with 63.39 ms previously. Maximum setup was 627.88 ms versus 701.23 ms. The highest process working set was 960,987,136 bytes, and the peak explicit device allocation was 201,347,072 bytes excluding library and driver state.

At batch 256, width 128, the automatic median fell from 31.3 to 27.5 µs and p95 fell from 44.7 to 32.4 µs. At batch 1, width 512, the automatic median fell from 6.8 to 4.6 µs. Batch 4, width 512 rose from 7.9 to 8.2 µs. The builds ran at different times on a shared display GPU, so the comparison includes variation in system load.

## Batch sweep

Each row describes a batch of M input rows with K features and a square K by K weight matrix. Time columns are pooled wall times in microseconds per call. The previous columns pool the three earlier runs. All other time columns pool the three new runs. Times are medians except for the 95th and 99th percentiles. Selection counts show CPU, direct CUDA transfers and staged CUDA transfers in that order. Counts use the individual trial ratios before pooling.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 34.80 | 0.30 | 0.40 | 0.40 | 15 / 0 / 0 | 13/15 | 15/15 |
| 4 | 128 | 0.70 | 0.70 | 25.80 | 0.60 | 0.70 | 0.80 | 15 / 0 / 0 | 12/15 | 15/15 |
| 16 | 128 | 2.60 | 2.40 | 28.50 | 2.00 | 2.20 | 2.30 | 15 / 0 / 0 | 14/15 | 15/15 |
| 64 | 128 | 10.00 | 9.90 | 36.45 | 8.20 | 9.20 | 10.30 | 15 / 0 / 0 | 13/15 | 15/15 |
| 256 | 128 | 31.30 | 28.60 | 119.70 | 27.50 | 32.40 | 35.60 | 15 / 0 / 0 | 13/15 | 15/15 |
| 1 | 512 | 6.80 | 6.50 | 42.25 | 4.60 | 5.10 | 7.60 | 15 / 0 / 0 | 14/15 | 15/15 |
| 4 | 512 | 7.90 | 8.60 | 30.50 | 8.20 | 10.90 | 11.70 | 15 / 0 / 0 | 15/15 | 14/15 |
| 16 | 512 | 28.60 | 28.60 | 47.80 | 28.50 | 66.30 | 120.90 | 4 / 11 / 0 | 15/15 | 13/15 |
| 64 | 512 | 93.20 | 114.90 | 118.30 | 93.60 | 138.00 | 230.20 | 1 / 0 / 14 | 15/15 | 15/15 |
| 256 | 512 | 152.60 | 460.50 | 190.30 | 146.50 | 209.50 | 323.20 | 0 / 0 / 15 | 15/15 | 15/15 |
| 1 | 2048 | 23.90 | 158.80 | 31.30 | 23.60 | 68.60 | 115.00 | 0 / 14 / 1 | 15/15 | 13/15 |
| 4 | 2048 | 31.00 | 172.90 | 42.00 | 30.80 | 71.30 | 123.00 | 0 / 15 / 0 | 14/15 | 14/15 |
| 16 | 2048 | 98.10 | 839.50 | 117.40 | 96.90 | 144.90 | 246.50 | 0 / 0 / 15 | 15/15 | 15/15 |
| 64 | 2048 | 156.60 | 3,120.60 | 194.70 | 149.40 | 217.30 | 326.20 | 0 / 0 / 15 | 15/15 | 15/15 |
| 256 | 2048 | 414.20 | 11,976.40 | 420.50 | 397.20 | 492.10 | 643.50 | 0 / 15 / 0 | 15/15 | 15/15 |

### Missed trials

Five misses used CUDA. At batch 16, width 512, two selected direct transfers when the held-out CPU measurements were faster. In run 1 at batch 1, width 2048, direct CUDA initially measured 23.7 µs but rose to 68.6 µs in confirmation. The initial staged estimate of 68.5 µs then won by 0.1 µs without an extra confirmation block. Staged inference took 67.5 µs against the explicit host GPU's 31.1 µs. Rechecking a previously excluded candidate when the leader slows is worth testing.

In the other three misses, automatic inference chose the faster device but ran slower than the explicit path in its own timing block. All six misses count. Excess is the percentage above the faster explicit median.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1 | 2048 | staged | 159.00 | 31.10 | 67.50 | 117.0% |
| 2 | 5 | 16 | 512 | direct | 28.50 | 46.55 | 43.10 | 51.2% |
| 3 | 1 | 1 | 2048 | direct | 159.40 | 31.20 | 57.60 | 84.6% |
| 3 | 2 | 16 | 512 | direct | 28.50 | 95.30 | 63.30 | 122.1% |
| 3 | 4 | 4 | 512 | CPU | 8.40 | 27.90 | 10.00 | 19.0% |
| 3 | 5 | 4 | 2048 | direct | 172.00 | 39.40 | 70.20 | 78.2% |

## Other workloads

First calls are separate from warmed timing. All latency columns are in microseconds. The 4096-square CPU case runs once per process for timing and correctness. Resident calls keep data on the GPU. Event time measures work on the CUDA stream. Queued time divides each group of 50 launches by 50. Resident throughput is rows per call divided by mean wall time in seconds.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 1.30 | 59.90 | 0.02 | 29.10 | 14.10 | 9.02 | 6.63 | 42.30 | 70.00 | 145,079 |
| 17 × 127 × 131 | 8.60 | 94.20 | 4.00 | 29.30 | 17.50 | 12.06 | 8.29 | 46.20 | 77.20 | 683,509 |
| 1024 square | 11,668.10 | 952.70 | 9,382.70 | 639.90 | 56.20 | 51.46 | 43.39 | 105.70 | 251.20 | 15,063,551 |
| 4096 square | 837,084.80 | 11,430.30 | First only | 9,941.35 | 1,777.60 | 1,771.46 | 1,860.22 | 2,282.90 | 2,524.60 | 2,196,264 |
| Demo | 1.60 | 125.10 | 0.01 | 39.30 | 19.30 | 13.15 | 12.76 | 68.00 | 125.90 | 62,969 |
| Three layers | 12.20 | 69.40 | 7.10 | 51.40 | 32.25 | 20.48 | 20.88 | 56.30 | 123.60 | 438,511 |
| Residual | 6.00 | 58.40 | 2.70 | 49.90 | 21.05 | 13.09 | 12.42 | 63.90 | 121.40 | 477,693 |

## Performance review

For the [regression review](../ROADMAP.md#measurement-and-release-criteria), use the median of the three previous per-run values as the reference for each metric. The table lists every mode where all three new runs exceeded that reference by more than 5% for median wall time or 10% for p95. Values are microseconds. No CPU or automatic mode crossed that threshold in all three runs.

Several explicit GPU modes did. For batch 4 at width 512, pooled resident wall p95 increased from 47.4 to 60.3 µs while CUDA event p95 rose only from 39.04 to 39.71 µs. For the residual network, host GPU wall p95 rose from 86.3 to 122.5 µs and event p95 also rose from 72.29 to 108.67 µs. This points to different contributions from host and GPU work. It does not establish a cause. The residual case never invokes the new CPU packing code. GPU utilization snapshots at worker launch ranged from 1% to 34%.

The automatic path also showed intermittent spikes. Pooled p95 at batch 1, width 2048 rose from 51.3 to 68.6 µs even though the median fell slightly. Before release, repeat the comparison on an isolated GPU with a host and stream timeline, including the 512-wide and residual cases.

| Workload | Mode | Metric | Prior 1 | Prior 2 | Prior 3 | New 1 | New 2 | New 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 | resident | p95 | 47.60 | 42.40 | 42.60 | 63.30 | 64.40 | 61.40 |
| 1 × 512 | host | p95 | 68.80 | 59.10 | 117.60 | 149.30 | 149.70 | 106.40 |
| 4 × 512 | resident | p95 | 46.50 | 46.40 | 52.40 | 60.30 | 57.70 | 62.00 |
| 64 × 2048 | resident | p95 | 78.10 | 43.60 | 54.00 | 77.60 | 74.50 | 78.40 |
| 1024 square | resident | p95 | 123.30 | 66.20 | 77.30 | 101.60 | 107.60 | 117.40 |
| Residual | host | median | 44.80 | 42.60 | 43.35 | 53.50 | 51.90 | 45.70 |
| Residual | host | p95 | 91.10 | 64.60 | 100.30 | 133.20 | 128.10 | 107.40 |
| Residual | resident | p95 | 53.80 | 49.10 | 48.00 | 73.10 | 57.70 | 64.00 |

## Verification and limits

- Windows passed 36/36 CPU tests and 61/61 CUDA-enabled tests in debug and fast builds. A separate fast CPU build targeting the baseline instruction set passed 36/36. Windows and Ubuntu 24.04 under WSL2 each passed 38/38 Python tests.
- NVIDIA Compute Sanitizer reported zero errors and zero leaked bytes for 25 CUDA integration tests and a separate three-second stress worker run.
- The [60-second mixed test](v1.0-steady-smoke.jsonl) passed six checkpoints. It completed 364,855 CPU and 729,710 CUDA requests, checked 15,287,132,616 output elements, and finished with no outstanding tracked allocations. Working set growth after warmup was 282,624 bytes. This test exercises explicit placement. Automatic selection is measured separately in the matrix.
- Both [simulated context loss](v1.0-steady-simulated.json) and [destruction of a drained private CUDA context](v1.0-steady-recovery.json) verified failed-request isolation, CPU fallback and a successful CUDA restart.
- The new audit passed this series 3/3 and rejected the [previous series](LATENCY.md) at 2/3. Both series used standard scheduling and the same thresholds.

A release candidate still needs dedicated GPU evidence, a full-day test on the candidate build, investigation of physical or in-flight device loss, and an approved production signing key and policy. The [earlier 24-hour test](V10.md#full-day-stress-test) covered a different revision.

## Reproduce

Collect three fresh files using the [qualification procedure](../docs/QUALIFICATION.md#performance-qualification). To replay the checked-in results from the repository root, run the following command.

```sh
python -B benchmarks/check_streak.py --revision 64552cb4262c3cd51a2676ad97773e8e6583528c benchmarks/v1.0-steady1.json benchmarks/v1.0-steady2.json benchmarks/v1.0-steady3.json
```

To inspect a single run, use `python -B benchmarks/qualify.py benchmarks/v1.0-steady1.json --summarize --release`. The collector prints per-mode median, p95, p99, throughput and memory peaks. The raw files also contain the CUDA versions, process scheduling, calibration data and sample order.
