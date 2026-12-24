# v1.0 latency under normal scheduling

> This report predates the [three consecutive passing runs](CONSISTENCY.md) with prepared CPU weights.

December 24, 2026 · [Tested build](https://github.com/AIndian/zig-ml-compiler/tree/f6d7c85) · [Release procedure](../docs/QUALIFICATION.md#performance-qualification) · [December 23 results](MATRIX.md)

**Two of three runs met the 70/75 requirement.** The latest build scored **70/75, 69/75 and 74/75** under normal scheduling. All three passed the shape and large GPU throughput checks. In total, 213 of 225 trials met the latency target (94.7%). Each run stands on its own. The second run remains a miss.

**Production release remains on hold.** The improvements are largest for small CPU batches and host-to-host CUDA inference. Setup costs more, and some explicit CPU workloads showed increased tail latency. The evidence below includes all runs, including the unsuccessful iterations.

## What changed

| Revision | Change and reason |
| --- | --- |
| [Original](https://github.com/AIndian/zig-ml-compiler/tree/40c145b) | We ran the previous implementation twice before the three final runs and once after them to check for changes in desktop conditions. The December 23 result was 65/75. |
| [Staging](https://github.com/AIndian/zig-ml-compiler/commit/ea1de93) | The [CPU kernel](../src/cpu.zig) computes multiple vectors of columns together for short batches. It keeps the feature order in each dot product. Automatic CUDA transfers can reuse one page-locked host allocation of up to 1 MiB. The collector records scheduling at launch. |
| [Adaptive](https://github.com/AIndian/zig-ml-compiler/commit/4def43a) | Restored the original full CPU tile loop after a slowdown at batch 64, width 2048. The selector times direct and staged GPU transfers separately because extra CPU copies can erase the benefit of page-locked memory. |
| [Sync](https://github.com/AIndian/zig-ml-compiler/commit/56d91cb) | [Synchronous CUDA requests](../src/cuda/request.zig) skip timing events when no device timestamp is needed. They still wait for the stream and return completed output. Calibration spends up to 20 ms extra per competitive path to measure sustained calls. |
| [Final](https://github.com/AIndian/zig-ml-compiler/commit/f6d7c85) | The [selector](../src/cuda/auto.zig) splits an extra 50 ms across paths within 50% of the fastest initial median. It keeps the original estimates, total sample counts and medians of up to 127 recent calls. This lets us check whether a longer sample predicts the next block of inference more accurately. |

## All runs

Each row represents five fresh processes on Windows 11 build 26300 with Zig 0.17.1 in fast mode, a Ryzen 7 9800X3D and a GeForce RTX 5090 driving the desktop. The NVIDIA driver was 621.47. The collector recorded normal priority (class 32) and equal process and system masks (65535, all 16 logical CPUs) at launch for every worker after the original revision. No run here used CPU affinity restrictions, raised priority or the alternate balanced timing schedule. Page-locked transfer buffers affect CUDA memory, independently of CPU scheduling.

A trial uses one process and one shape. Divide the median automatic latency by the smaller of the median CPU and explicit host GPU latencies in that trial. A ratio ≤1.10 passes. Each run needs **70 of 75 trials**, **14 of 15 shape medians** and **90% of direct tuned cuBLASLt throughput** on each large product. The two width columns show that throughput ratio. Setup is median time in milliseconds to initialize the automatic runner on a cache miss, including calibration. The original records lack worker scheduling evidence and cannot qualify under the new rule.

| Run and raw samples | Workers | Trials | Shapes | 1024 | 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original](v1.0-latency-baseline.json) | Unrecorded | 66/75 | 14/15 | 100.04% | 100.50% | 8.53 | Comparison |
| [Staging 1](v1.0-latency-staged.json) | 5/5 | 72/75 | 15/15 | 98.33% | 100.14% | 8.00 | Pass |
| [Staging 2](v1.0-latency-repeat1.json) | 5/5 | 70/75 | 15/15 | 99.29% | 100.04% | 7.90 | Pass |
| [Staging 3](v1.0-latency-repeat2.json) | 5/5 | 69/75 | 15/15 | 101.72% | 99.98% | 7.57 | Hold |
| [Original repeat](v1.0-latency-control.json) | Unrecorded | 69/75 | 14/15 | 100.56% | 100.26% | 8.20 | Comparison |
| [Adaptive 1](v1.0-latency-adaptive1.json) | 5/5 | 68/75 | 15/15 | 100.05% | 100.00% | 12.95 | Hold |
| [Adaptive 2](v1.0-latency-adaptive2.json) | 5/5 | 70/75 | 15/15 | 99.95% | 99.97% | 12.62 | Pass |
| [Adaptive 3](v1.0-latency-adaptive3.json) | 5/5 | 69/75 | 15/15 | 99.19% | 100.03% | 12.29 | Hold |
| [Sync 1](v1.0-latency-sync1.json) | 5/5 | 69/75 | 15/15 | 103.93% | 99.64% | 54.23 | Hold |
| [Sync 2](v1.0-latency-sync2.json) | 5/5 | 73/75 | 15/15 | 124.93% | 100.02% | 56.28 | Pass |
| [Sync 3](v1.0-latency-sync3.json) | 5/5 | 66/75 | 14/15 | 100.63% | 100.56% | 57.51 | Hold |
| [Final 1](v1.0-latency-final1.json) | 5/5 | 70/75 | 15/15 | 100.08% | 100.32% | 64.07 | Pass |
| [Final 2](v1.0-latency-final2.json) | 5/5 | 69/75 | 14/15 | 99.64% | 100.32% | 63.30 | Hold |
| [Final 3](v1.0-latency-final3.json) | 5/5 | 74/75 | 15/15 | 99.14% | 100.54% | 62.86 | Pass |
| [Original after tests](v1.0-latency-postcontrol.json) | Unrecorded | 65/75 | 15/15 | 96.46% | 100.38% | 8.31 | Comparison |

### Latency and setup cost

- At batch 4, width 512, the first two original runs took 41.7 and 28.5 µs for automatic inference. The final runs took 7.7, 8.0 and 8.1 µs. All 15 final trials used CPU.
- At batch 4, width 2048, the initial staging change increased automatic time to 43.8–45.7 µs from 40.0–40.5 µs. All 15 final trials used direct CUDA, with a pooled median of 31.0 µs. At batch 64 and the same width, staged CUDA took 156.6 µs, down from 198.3 µs in the first original run.
- Median setup rose from 8.53 ms in the first original run to 63.39 ms across the final runs. Maximum setup rose from 563.30 to 701.23 ms. The 50 ms allowance applies only to extra confirmation calls and is checked after each prediction. It excludes preparation, initial passes and output checks. Reuse a runner or its cache across requests. Set `confirmation_ns` to zero to skip confirmation when startup dominates. See [CUDA selection](../docs/CUDA.md#choosing-a-device).
- For each chosen path we calculated the absolute difference between the estimated and measured automatic median, divided by the measured median. Across 225 trials, median error fell from 4.35% using the initial estimate to 2.82% after confirmation. The 107 CPU selections improved from 8.00% to 3.95%. At batch 256, width 128, the error fell from 36.51% to 1.34%. At batch 64, width 128, it rose from 6.36% to 13.64%. These comparisons use the same selected path for both estimates. They measure prediction quality. A separate experiment would be needed to isolate the effect of confirmation on the pass count.

## Measurement details

The [Zig timing code](../src/qualify.zig) stayed unchanged. The five processes rotate the same 22 workloads and mode order. Each mode uses 20 warmups and 1,000 timed calls per process. Each run records 520,000 timed calls. Across 15 runs this gives **7,800,000 timed calls** and 5,772,012,600 output elements checked at block endings. The worker checks first results and every output element at the end of each measured block. It does not check every invocation. All FP32 output checks passed.

Calibration uses separate input data. The worker destroys the runner, reloads the cached selection and measures completed host-to-host predictions. The explicit GPU control uses the caller’s buffers and records CUDA events. The automatic GPU path may stage both transfers and skips events. Wall time includes both copies when staged and the wait for completion. This comparison answers how fast the public automatic API is relative to the established controls. It cannot establish which transport would be fastest if every path used the same instrumentation.

### Batch sweep

All time columns below show pooled wall time in microseconds per call unless labeled otherwise. The prior columns use the first original run. The new columns use all three final runs. Times are medians except for the 95th and 99th percentiles (p95 and p99). Each input has the given batch size and width, with a square weight matrix. The three choice counts show how often the cached decision used CPU, direct CUDA or staged CUDA. Pass counts use individual process ratios before pooling.

| Batch | Width | Prior CPU | CPU | GPU host | Prior auto | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.40 | 0.30 | 34.80 | 0.40 | 0.30 | 0.60 | 0.70 | 15 / 0 / 0 | 13/15 |
| 4 | 128 | 1.40 | 0.70 | 30.80 | 1.40 | 0.70 | 1.00 | 1.10 | 15 / 0 / 0 | 12/15 |
| 16 | 128 | 2.30 | 2.80 | 35.00 | 2.40 | 2.60 | 3.10 | 3.30 | 15 / 0 / 0 | 14/15 |
| 64 | 128 | 10.00 | 10.50 | 39.35 | 10.10 | 10.00 | 11.70 | 13.40 | 15 / 0 / 0 | 13/15 |
| 256 | 128 | 29.90 | 29.00 | 123.50 | 33.00 | 31.30 | 44.70 | 51.40 | 15 / 0 / 0 | 13/15 |
| 1 | 512 | 17.90 | 6.70 | 30.40 | 17.50 | 6.80 | 8.60 | 9.40 | 15 / 0 / 0 | 14/15 |
| 4 | 512 | 69.60 | 8.00 | 30.80 | 41.70 | 7.90 | 10.80 | 12.60 | 15 / 0 / 0 | 15/15 |
| 16 | 512 | 36.40 | 30.90 | 50.90 | 34.00 | 28.60 | 59.80 | 133.70 | 2 / 13 / 0 | 15/15 |
| 64 | 512 | 114.90 | 117.00 | 122.60 | 115.30 | 93.20 | 161.70 | 333.40 | 0 / 0 / 15 | 15/15 |
| 256 | 512 | 460.50 | 472.80 | 196.70 | 192.40 | 152.60 | 240.80 | 424.80 | 0 / 0 / 15 | 15/15 |
| 1 | 2048 | 820.70 | 159.30 | 32.80 | 32.10 | 23.90 | 51.30 | 114.70 | 0 / 15 / 0 | 15/15 |
| 4 | 2048 | 3,286.10 | 180.10 | 45.40 | 40.00 | 31.00 | 75.40 | 189.30 | 0 / 15 / 0 | 14/15 |
| 16 | 2048 | 837.40 | 873.80 | 128.00 | 126.50 | 98.10 | 178.10 | 362.90 | 0 / 0 / 15 | 15/15 |
| 64 | 2048 | 3,116.50 | 3,241.25 | 201.70 | 198.30 | 156.60 | 253.40 | 443.00 | 0 / 0 / 15 | 15/15 |
| 256 | 2048 | 11,801.75 | 12,744.65 | 438.60 | 431.20 | 414.20 | 557.80 | 693.30 | 0 / 15 / 0 | 15/15 |

### Missed trials

In all 12 misses, the selected device was the faster standalone device in that process. Eleven misses were CPU calls. Ten occurred at width 128. Five of the twelve misses differed from the faster median by just 0.10 µs. For example, 0.40 versus 0.30 µs produces a 33.3% miss. The test keeps the same relative limit at every size. Three misses at batch 4, width 128 caused the one failed shape median in run 2.

The explicit and automatic CPU paths invoke the same compiled model in separate timing blocks. Costs from dispatch, clock changes, measurement granularity, block order and other desktop work are hard to distinguish from these samples. The table includes every miss without rounding the ratios before scoring.

| Run | Process | Batch | Width | Choice | CPU | GPU host | Auto | Over faster path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 64 | 128 | CPU | 9.80 | 53.40 | 10.80 | 10.2% |
| 1 | 2 | 256 | 128 | CPU | 30.45 | 140.10 | 40.60 | 33.3% |
| 1 | 2 | 1 | 128 | CPU | 0.30 | 40.45 | 0.40 | 33.3% |
| 1 | 3 | 4 | 2048 | direct | 174.30 | 58.00 | 72.25 | 24.6% |
| 1 | 3 | 64 | 128 | CPU | 7.70 | 36.30 | 10.10 | 31.2% |
| 2 | 1 | 4 | 128 | CPU | 0.80 | 33.55 | 0.90 | 12.5% |
| 2 | 4 | 1 | 128 | CPU | 0.30 | 29.70 | 0.40 | 33.3% |
| 2 | 4 | 4 | 128 | CPU | 0.70 | 34.50 | 0.80 | 14.3% |
| 2 | 4 | 16 | 128 | CPU | 2.50 | 34.60 | 2.80 | 12.0% |
| 2 | 5 | 4 | 128 | CPU | 0.70 | 30.50 | 0.80 | 14.3% |
| 2 | 5 | 256 | 128 | CPU | 29.00 | 120.80 | 36.10 | 24.5% |
| 3 | 5 | 1 | 512 | CPU | 6.50 | 75.60 | 7.60 | 16.9% |

### GPU throughput and cold start

For each large square product, the resident path keeps data on the device and the direct control launches the same tuned cuBLASLt operation without the graph walker. Divide mean direct wall time by mean resident wall time per process and take the median of the five ratios for each run. Event time measures the GPU stream. Queued time divides a group of 50 launches by 50. The 4,096-square CPU product gets one correctness and first-call measurement per process.

| Width | CPU | GPU host | Resident | Event | Direct | Queued | Resident p95 | Resident p99 | Peak GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 10,712.90 | 662.80 | 56.50 | 51.58 | 57.30 | 44.89 | 99.00 | 271.10 | 12,587,520 |
| 4096 | First only | 10,270.40 | 1,814.00 | 1,781.47 | 1,818.40 | 1,864.80 | 2,196.90 | 2,475.30 | 201,347,072 |

Resident throughput in the final runs ranged from 99.14% to 100.54% of the direct control. The 124.93% reading for Sync 2 at width 1024 came from a much slower direct timing block in several processes. For example, the second process recorded median direct and resident event times of 76.1 and 53.6 µs. Both paths used the same tuned product. The later runs do not support a sustained 25% gain.

The largest final working set was 961,130,496 bytes. The peak explicit device allocation was 201,347,072 bytes, excluding driver and library internals. The [staging limit](../docs/CUDA.md#choosing-a-device) is 1 MiB of host memory per automatic runner. At batch 256 and width 2048, combined input and output require 4 MiB, so the selector used direct transfers.

The remaining cases include two irregular shapes, the demo network, a three-layer network and a residual network. Open and prepare are in milliseconds. First calls and warm medians are in microseconds. Resident throughput divides batch size by mean wall time in seconds. Each worker measures loading the CUDA libraries once, so all its rows report the same open time. Preparation includes model and request creation and, on the large products, tuning.

| Model | Open ms | Prepare ms | First CPU | First GPU host | CPU | GPU host | Resident | Queued | Resident examples/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 55.35 | 0.47 | 1.00 | 50.00 | 0.02 | 29.70 | 14.20 | 6.77 | 144,413 |
| 17 × 127 × 131 | 55.35 | 0.40 | 10.50 | 107.50 | 4.20 | 29.30 | 18.00 | 8.23 | 676,020 |
| 1024 square | 55.35 | 15.66 | 13,502.60 | 924.90 | 10,712.90 | 662.80 | 56.50 | 44.89 | 15,776,947 |
| 4096 square | 55.35 | 398.00 | 961,147.80 | 11,536.90 | First only | 10,270.40 | 1,814.00 | 1,864.80 | 2,161,851 |
| Demo | 55.35 | 0.69 | 1.60 | 145.60 | 0.01 | 44.00 | 20.30 | 14.09 | 62,770 |
| Three layers | 55.35 | 0.43 | 12.40 | 106.80 | 8.00 | 52.30 | 33.90 | 21.24 | 408,926 |
| Residual | 55.35 | 0.76 | 7.50 | 55.30 | 2.90 | 43.60 | 19.60 | 12.92 | 562,895 |

## Regression checks

The [roadmap](../ROADMAP.md#measurement-and-release-criteria) calls for investigation when a median rises by more than 5% or a p95 rises by more than 10% and two reruns confirm the change. The table shows every metric that exceeded its limit in all three final runs against either the first original run or the original run repeated after testing. All values are in microseconds. The intermediate original repeat is included for comparison.

The final control scored 65/75, versus 66/75 and 69/75 earlier. It also showed how much the same revision varied across the day. At batch 256, width 512, CPU p95 went from 500.3 to 615.3 µs on unchanged code, overlapping the final runs. By contrast, CPU p95 at batch 64, width 512 exceeded the limit in all three final runs against both the first and last controls. The automatic p95 at batch 16, width 512 also exceeded the limit compared with the last control. That case split between CPU and direct CUDA in the new build, with direct CUDA chosen 13 times.

The original and final runs were sequential on a shared desktop. The GPU utilization snapshots before final workers ranged from 2% to 33%. These are point readings, so they cannot isolate contention or establish a cause. Before release, repeat the paired comparison on an isolated host, focusing on width 512 and collecting CPU frequency, thread scheduling and GPU activity alongside the timing blocks.

| Workload | Mode | Metric | Original | Original repeat | Final 1 | Final 2 | Final 3 | Original after tests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 128 | host | median | 41.40 | 48.10 | 29.95 | 32.70 | 29.75 | 27.90 |
| 16 × 128 | cpu | p95 | 2.50 | 2.60 | 3.00 | 3.50 | 2.90 | 3.10 |
| 16 × 128 | host | median | 29.10 | 41.90 | 36.75 | 35.30 | 33.25 | 38.55 |
| 64 × 128 | host | median | 40.70 | 41.20 | 40.30 | 39.20 | 38.60 | 36.70 |
| 64 × 128 | queued | p95 | 15.44 | 13.29 | 18.91 | 14.36 | 13.65 | 11.76 |
| 1 × 512 | host | median | 27.70 | 27.70 | 29.90 | 30.10 | 33.00 | 42.35 |
| 16 × 512 | auto | p95 | 54.60 | 55.60 | 60.80 | 57.80 | 61.30 | 41.00 |
| 64 × 512 | cpu | p95 | 146.90 | 170.50 | 172.40 | 183.40 | 183.70 | 145.20 |
| 64 × 512 | queued | p95 | 22.69 | 22.86 | 27.35 | 23.70 | 31.05 | 20.40 |
| 256 × 512 | cpu | p95 | 500.30 | 489.30 | 620.70 | 652.80 | 601.10 | 615.30 |
| 4 × 2048 | host | median | 42.20 | 46.50 | 46.40 | 44.80 | 45.20 | 43.75 |
| 256 × 2048 | cpu | median | 11,801.75 | 12,014.95 | 12,517.35 | 12,830.75 | 13,111.15 | 12,479.00 |
| 256 × 2048 | cpu | p95 | 12,322.40 | 12,682.10 | 13,922.10 | 17,592.00 | 14,064.60 | 15,184.50 |
| 1024 square | cpu | median | 9,321.45 | 9,454.30 | 9,871.15 | 11,569.30 | 10,651.80 | 9,736.15 |
| 1024 square | cpu | p95 | 9,666.80 | 9,810.70 | 11,454.70 | 15,468.40 | 12,065.80 | 10,725.20 |
| Three layers | cpu | median | 7.00 | 7.20 | 7.80 | 8.40 | 7.40 | 7.30 |
| Three layers | cpu | p95 | 7.90 | 7.90 | 9.40 | 10.90 | 9.10 | 8.60 |

## Verification and release status

- Windows passed 34/34 CPU tests and 58/58 CUDA-enabled tests in both debug and fast builds. The Python suite passed 33/33 on Windows and 33/33 on Ubuntu 24.04 under WSL2. Zig formatting passed.
- NVIDIA Compute Sanitizer reported zero errors and zero leaked bytes for all 24 CUDA tests and a separate three-second mixed worker run.
- The [60-second mixed test](v1.0-latency-smoke.jsonl) passed six checkpoints with 351,085 CPU and 702,170 CUDA requests. It verified 14,710,180,632 output elements, with 237,568 bytes of working set growth after warmup and no outstanding host or device bytes at teardown. The worker exercises explicit placement. Automatic selection is exercised separately in the matrix.
- Both [simulated context loss](v1.0-latency-simulated.json) and [destruction of a drained private context](v1.0-latency-recovery.json) verified failed-request isolation, CPU fallback and a successful CUDA restart. Neither drill resets the desktop GPU.

Before production, investigate the remaining timing regressions, repeat qualification on trusted dedicated GPU hosts and run the full 24 hours on the exact candidate. The [previous full-day pass](V10.md#full-day-stress-test) covers an earlier build. In-flight device loss and physical GPU failure remain untested. Production packaging still requires an approved signing key and trusted signer policy. See the [release roadmap](../ROADMAP.md#measurement-and-release-criteria).

## Reproduce

Use a clean checkout with Zig 0.17.1 and the [CUDA prerequisites](../docs/CUDA.md). Use a new file for every collection. The [collector](qualify.py) returns a failing exit status for a missed target after recording the measurements. Replay the other samples by substituting their filenames. Omit `--release` to inspect the original comparison files without the worker records.

```sh
python -B benchmarks/qualify.py fresh.json --processes 5 --release
python -B benchmarks/qualify.py benchmarks/v1.0-latency-final1.json --summarize --release
```

The summary prints median, p95, p99 and examples per second for every mode, plus memory peaks and counts. The raw files also record the revision, build, per-process GPU snapshots, calibration decisions and individual timings.
