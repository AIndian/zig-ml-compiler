# Seven GPU latency checks

The [January confirmation](SEVEN_CONFIRM.md) repeated these checks on the same compiler code. It passed 225/225 dispatch trials and two of seven GPU latency targets consistently.

December 30, 2026 – January 2, 2027 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/6005c8c5c49ebf4ad2260038e71c1ed2cde7119b) · [Previous results](FORTY.md) · [Qualification](../docs/QUALIFICATION.md#performance-qualification)

**Release remains on hold.** Under normal scheduling, the guarded build passed **74/75, 71/75 and 72/75** automatic dispatch trials. All 45 shape checks and six throughput checks passed. The residual median met its 12.495 µs limit three times. Direct 1024-square p95 passed once. Five resident p95 checks missed all three times. The full scan also found 23 other repeated misses against the original reference.

## What held up under load

The same-day [control](v1.0-seven-control1.json) reran the unmodified [previous source](https://github.com/AIndian/zig-ml-compiler/tree/a77ae1272524950bfceb163671c50ee228d600aa). It scored 73/75, down from 75/75 in each saved run. The control missed all seven absolute limits. Even 4096-square direct cuBLASLt p95 rose from 2,073.4 to 2,563.1 µs, including a rise from 2,045.888 to 2,493.792 µs inside the CUDA event pair. That code bypasses the compiler's replay logic. The experiment shows a broad slowdown on this desktop. A single control cannot identify its cause or isolate the effect of each code change.

The table pools raw observations within each build before computing a statistic. The control has 5,000 calls per row and each three-run series has 15,000. All times are microseconds. Wall time covers the call through completion. The event column measures time between CUDA events in the guarded build. The two percentiles can come from different calls.

| Case | Mode | Metric | Limit | Previous | First | Control | Guarded | Guarded event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | p95 | 62.7 | 65 | 97.7 | 98.7 | 102.7 | 71.584 |
| Residual | resident | median | 12.495 | 13 | 12.3 | 12.8 | 12.2 | 6.368 |
| Residual | resident | p95 | 37.95 | 40.5 | 55 | 41.7 | 44.6 | 36.768 |
| 16 × 128 | resident | p95 | 38.06 | 39 | 59.2 | 40.9 | 45.3 | 35.776 |
| 16 × 2048 | resident | p95 | 44.66 | 46.8 | 60.7 | 49.3 | 55.4 | 40.96 |
| 64 × 2048 | resident | p95 | 30.69 | 34.2 | 45.8 | 40.6 | 42.6 | 23.04 |
| 3 × 5 × 7 | resident | p95 | 40.81 | 41.2 | 54.6 | 45.3 | 41.9 | 34.24 |

All five targeted resident p95 values improved from the first candidate to the guarded build. Four of the five still exceeded the same-day control. Automatic 4 × 2048 improved from 12/15 to 15/15 dispatch trials, while the overall total fell from 219/225 to 217/225. The automatic median at 16 × 512 fell from 19.3 µs in the previous series to 17 µs, but a slow GPU calibration led to a CPU choice that missed once. The other seven misses used staged CUDA transfers.

## Run history

All seven fresh matrices were collected on December 30 using a Ryzen 7 9800X3D and an RTX 5090. Each used five fresh processes with normal Windows priority and the full CPU mask, 22 workloads, 520,000 timed predictions and 384,800,840 values checked at block boundaries. No other benchmark or stress test ran alongside them. Previous rows are the historical [FORTY results](FORTY.md). First uses [b1b9afb](https://github.com/AIndian/zig-ml-compiler/tree/b1b9afb09e76db2ed0f39c7a84552a734f5faff7). Control uses the previous source. Guarded uses [6005c8c](https://github.com/AIndian/zig-ml-compiler/tree/6005c8c5c49ebf4ad2260038e71c1ed2cde7119b).

The 1024 and 4096 columns give the median of the five worker ratios of resident throughput to direct cuBLASLt throughput. Setup times are medians across sweep calibrations and across all replay preparations. Release performance checks require at least 70/75 individual trials, 14/15 shapes and 90% throughput for each control. The stricter goal is **75/75 on every run** with all seven absolute limits met and no new repeated flags.

| Run and raw samples | Dispatch | Shapes | 1024 | 4096 | Calibration ms | Replay setup ms | Release checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous 1](v1.0-forty-wide-1.json) | 75/75 | 15/15 | 103.91% | 100.46% | 54.8087 | 0.6332 | Pass |
| [Previous 2](v1.0-forty-wide-2.json) | 75/75 | 15/15 | 102.81% | 100.45% | 54.5738 | 0.6444 | Pass |
| [Previous 3](v1.0-forty-wide-3.json) | 75/75 | 15/15 | 101.87% | 100.49% | 54.6134 | 0.6168 | Pass |
| [First 1](v1.0-seven-1.json) | 73/75 | 15/15 | 114.00% | 100.67% | 54.7405 | 0.651 | Pass |
| [First 2](v1.0-seven-2.json) | 73/75 | 15/15 | 104.08% | 101.35% | 54.6928 | 0.6612 | Pass |
| [First 3](v1.0-seven-3.json) | 73/75 | 15/15 | 103.06% | 100.34% | 54.6994 | 0.6578 | Pass |
| [Control 1](v1.0-seven-control1.json) | 73/75 | 15/15 | 103.64% | 100.79% | 54.7452 | 0.6469 | Pass |
| [Guarded 1](v1.0-seven-guard-1.json) | 74/75 | 15/15 | 146.83% | 101.95% | 54.4413 | 0.707 | Pass |
| [Guarded 2](v1.0-seven-guard-2.json) | 71/75 | 15/15 | 101.67% | 100.13% | 52.6123 | 0.7443 | Pass |
| [Guarded 3](v1.0-seven-guard-3.json) | 72/75 | 15/15 | 104.18% | 99.86% | 54.5826 | 0.7126 | Pass |

## Seven limits and new misses

The [verifier](review_seven.py) reconstructs the five remaining and two added flags using nine historical matrices. The limit is the median of the three [original reference](NARROW.md) statistics plus 5% for the median or 10% for p95. The p95 is the time at or below which 95% of measurements finish. Each run pools its five workers before computing percentiles. Comparisons use unrounded nanoseconds. A repeated flag requires three misses. A full pass requires three hits.

The first seven rows are the targets. Previous is the median of the three FORTY statistics. Run columns show the guarded build in microseconds per prediction. New identifies any other metric exceeding its original limit in all three guarded runs. Against the original set of 40, 30 flags cleared and 10 persisted. The total of 28 repeated flags is the same under either grouping. Using the more recent FORTY runs as the baseline instead would flag 38 metrics.

| Workload | Mode | Metric | Limit | Previous | Run 1 | Run 2 | Run 3 | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | p95 | 62.7 | 65.4 | 122.8 | 121.5 | 59.8 | 1/3 |
| Residual | resident | median | 12.495 | 13 | 12.2 | 12 | 12.4 | 3/3 |
| Residual | resident | p95 | 37.95 | 40.3 | 43.4 | 47.3 | 44.3 | 0/3 |
| 16 × 128 | resident | p95 | 38.06 | 38.4 | 46 | 54.3 | 41.3 | 0/3 |
| 16 × 2048 | resident | p95 | 44.66 | 47 | 56.3 | 58.4 | 52.9 | 0/3 |
| 64 × 2048 | resident | p95 | 30.69 | 32.6 | 40.1 | 43.4 | 43.4 | 0/3 |
| 3 × 5 × 7 | resident | p95 | 40.81 | 41.2 | 41.7 | 41.7 | 41.9 | 0/3 |
| 4 × 2048 | auto | p95 | 34.1 | 33.2 | 41.9 | 43 | 37.8 | New |
| 4096 square | direct | p95 | 2,190.76 | 2,076.1 | 2,610.1 | 2,704.1 | 2,429.3 | New |
| 1 × 128 | host | p95 | 45.54 | 41.4 | 83 | 84.9 | 45.6 | New |
| 1 × 512 | host | p95 | 57.31 | 45.1 | 66.7 | 68.8 | 72 | New |
| 16 × 128 | host | p95 | 58.63 | 41.5 | 80 | 85.3 | 83.8 | New |
| 64 × 128 | host | p95 | 61.82 | 42.8 | 82.4 | 67.7 | 62.5 | New |
| 4096 square | queued | p95 | 2,010.0674 | 1,859.582 | 2,196.592 | 2,343.068 | 2,101.156 | New |
| 4 × 2048 | queued | p95 | 15.0832 | 14.05 | 16.966 | 17.288 | 15.152 | New |
| 256 × 2048 | queued | p95 | 45.353 | 41.548 | 50.42 | 51.766 | 51.706 | New |
| Demo | resident | p95 | 42.02 | 41 | 83 | 82.6 | 42.7 | New |
| 4096 square | resident | p95 | 2,188.67 | 2,072.2 | 2,566.6 | 2,751.3 | 2,296.4 | New |
| 1 × 512 | resident | p95 | 43.78 | 43 | 85.4 | 49.8 | 80.8 | New |
| 1 × 2048 | resident | p95 | 47.63 | 44.4 | 66.2 | 48.7 | 50 | New |
| 4 × 128 | resident | p95 | 37.84 | 37.6 | 47.5 | 40 | 42.1 | New |
| 4 × 512 | resident | p95 | 47.19 | 42.6 | 52.4 | 82.5 | 52 | New |
| 4 × 2048 | resident | p95 | 43.78 | 45.2 | 69.7 | 52.1 | 66.1 | New |
| 16 × 512 | resident | p95 | 45.54 | 42.5 | 54.9 | 87.1 | 60.4 | New |
| 64 × 128 | resident | p95 | 43.67 | 41.8 | 51.8 | 70.7 | 76.9 | New |
| 64 × 512 | resident | p95 | 45.76 | 41.6 | 52.5 | 85.8 | 47 | New |
| 256 × 128 | resident | p95 | 41.69 | 41.8 | 45 | 44.8 | 56.1 | New |
| 256 × 512 | resident | p95 | 46.86 | 45.8 | 54.1 | 62.3 | 46.9 | New |
| Three layers | resident | p95 | 47.08 | 45.3 | 81.6 | 80.8 | 62.3 | New |
| 17 × 127 × 131 | resident | p95 | 45.65 | 41.7 | 86.8 | 50.6 | 86.9 | New |

The separate automatic p95 checks for 1 × 512 and 64 × 128 passed three times each. Host median at 4 × 128 passed three times. Resident p95 at 256 × 128 and 256 × 2048 passed twice each. At 256 × 2048 the three runs measured 51.4, 72.3 and 47.4 µs against the strict 69.08 µs limit. Pooled p99 increased from 91.3 to 274.2 µs.

## Compiler and runtime changes

- The [128-wide kernel](../src/cuda/dense128.ptx) limits bias and shortcut loads to the four lanes per warp that write output. All lanes still perform the same reductions. The [tiny kernel](../src/cuda/tiny.ptx) handles a small FP32 product with bias and ReLU in one block without packing. All 15 guarded workers used it for 3 × 5 × 7. [Tests](../tests/tiny.zig) check changed inputs, feature tails and fallback.
- The [tuner](../src/cuda/tune.zig) tests an extra split of the inner dimension when cuBLASLt accepts the settings and memory fits. It retains the first heuristic, the four-candidate limit, numerical checks and the 5% throughput shortlist. At 1024 square the direct control and resident replay use the same selected algorithm.
- The [automatic runner](../src/cuda/auto.zig) waits on its private stream for staged copy kernels. Both host copies, GPU work and the wait remain inside the timer. Explicit host calls retain two events. [Tests](../tests/replay.zig) check mode changes, wait failures and output visibility.
- The [resident runner](../src/cuda/resident.zig) can detect a sustained stall. Five calls over budget in eight enable adaptive submission for 64 future calls. A regular spike every fourth call cannot trigger the switch on its own. The helper can submit a launch after slow starts. The caller still waits for every prediction. The budget selects the submission path and has no effect on the acceptance limits.

### Selection and setup cost

Counts are out of 15 workers. Offered means the explicit model accepted the extra configuration for measurement. Selected means it won. Auto selected counts separate automatic calibrations. The square control has no automatic calibration. Preparation and calibration times are milliseconds.

| Product | Extra partitions | Offered | Selected | Auto selected | Previous prep ms | Prep ms | Previous calibration ms | Calibration ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 2048 | 10 | 15 | 10 | 7 | 1.573 | 15.1763 | 91.6153 | 107.9797 |
| 64 × 2048 | 5 | 15 | 8 | 6 | 1.6774 | 17.9339 | 203.8903 | 228.9165 |
| 1024 × 1024 | 2 | 15 | 1 | — | 43.3635 | 43.6048 | 0 | 0 |

### Resident submission

Each row accounts for 15,300 calls including warmups. Local includes all calls checked against the trigger, 26.5 µs for captured event pairs and 37 µs for the two shorter wide products. Recovery counts subsequent calls that used the adaptive policy. Helper starts are a subset of recovery calls. The 256 × 2048 and 1024-square controls retain the original adaptive policy throughout.

| Case | Local | Over trigger | Activations | Recovery | Helper starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 14660 | 3743 | 10 | 640 | 55 |
| 1 × 128 | 14724 | 3848 | 9 | 576 | 51 |
| 4 × 128 | 14596 | 3728 | 11 | 704 | 66 |
| 16 × 128 | 14304 | 3701 | 16 | 996 | 128 |
| 64 × 128 | 14220 | 3691 | 17 | 1080 | 106 |
| 256 × 128 | 14788 | 3895 | 8 | 512 | 36 |
| 16 × 2048 | 13968 | 2322 | 21 | 1332 | 168 |
| 64 × 2048 | 15021 | 836 | 5 | 279 | 30 |
| Residual | 14980 | 3899 | 5 | 320 | 8 |

### Diagnostic probes

The [probe export](v1.0-seven-probes.csv) contains 11,473 window summaries from local Zig experiments with the same FP32 fixtures. The probes rotated variants, warmed up 20 times and checked output after each block. Times are nanoseconds. For `rot`, `dense`, `variant` and `focused`, mid is sorted index N/2. The two later probes split 1,000 calls into ten windows of 100 and use index 49. The p95 and p99 indices are floor(N × percentile) minus one. Blank event cells indicate unavailable statistics. These diagnostic summaries are separate from the qualification samples.

- `rot` compared graph, stream and event reuse. `dense` varied block width and row reuse. Neither reliably solved the tail misses. In `variant`, predicated loads reduced the median of residual block midpoints from 12.95 to 11.95 µs (`base` to `fewer`). The median block p95 rose from 51.85 to 64.7 µs.
- `focused` compares cuBLASLt configurations. The variant field gives candidate index, algorithm ID, tile ID, partition count and stage ID. At 16 × 2048 the ten-part candidate improved the median block midpoint from 22.1 to 20.3 µs while block p95 rose from 48.5 to 52.6 µs. The tuner measures candidates on the current device.
- `hostprobe` compares completion methods. Switching from `staged` to `stream` reduced median window midpoints from 24.6 to 22.5 µs at 4 × 2048, 18.9 to 16.5 µs at 16 × 512 and 26.7 to 24.6 µs at 256 × 128. Median window p95 at 4 × 2048 rose from 28.5 to 29.45 µs.
- `steady` tested sustained stalls. At 16 × 2048, the separate-event control had nine of 180 windows with a midpoint at least 12 µs above the tenth percentile of its window midpoints. Guarded submission had zero. Median window p95 remained close at 46.65 and 46.85 µs.
- On January 2 a [CPU probe](v1.0-seven-cpu.txt) compared 11 compact weight layouts over five rotated blocks of 24 warmups and 100 measured calls per layout and shape. All matched the exact fixtures. The fastest 16 × 512 median was 29.0 µs against 29.6 µs for the default. The alternative's p95 rose from 35.5 to 41.7 µs. The compiler retains the original CPU layout.

## CPU and automatic dispatch

The following times are pooled wall microseconds per prediction for the guarded build, with previous automatic medians for comparison. Route counts list CPU, direct transfers and staged transfers. A pass requires an automatic median within 10% of the faster standalone backend in the same worker.

| Batch × width | CPU | Host | Previous auto | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 | 0.3 | 16.2 | 0.2 | 0.2 | 0.3 | 0.3 | 15 / 0 / 0 | 15/15 |
| 4 × 128 | 0.7 | 16.1 | 0.5 | 0.5 | 0.5 | 0.5 | 15 / 0 / 0 | 15/15 |
| 16 × 128 | 2.5 | 27.2 | 1.7 | 1.7 | 1.8 | 1.9 | 15 / 0 / 0 | 15/15 |
| 64 × 128 | 10.8 | 20.2 | 6.8 | 6.7 | 8.6 | 13.3 | 15 / 0 / 0 | 15/15 |
| 256 × 128 | 28.9 | 29.6 | 26.7 | 27.3 | 29.6 | 47.4 | 9 / 0 / 6 | 15/15 |
| 1 × 512 | 6.6 | 21.3 | 3.2 | 3.4 | 3.7 | 4.2 | 15 / 0 / 0 | 15/15 |
| 4 × 512 | 10 | 20.8 | 7.2 | 7 | 7.4 | 9.2 | 15 / 0 / 0 | 15/15 |
| 16 × 512 | 30.5 | 22.9 | 19.3 | 17 | 37.2 | 86 | 1 / 0 / 14 | 14/15 |
| 64 × 512 | 116 | 31.7 | 28.9 | 26.7 | 50.5 | 157.8 | 0 / 0 / 15 | 14/15 |
| 256 × 512 | 465.4 | 79.4 | 75.6 | 72.7 | 126.3 | 316.7 | 0 / 0 / 15 | 15/15 |
| 1 × 2048 | 159.7 | 22.4 | 19.5 | 17.4 | 41.9 | 92.8 | 0 / 0 / 15 | 13/15 |
| 4 × 2048 | 176.4 | 27.6 | 24.6 | 22.5 | 41.1 | 92.5 | 0 / 0 / 15 | 15/15 |
| 16 × 2048 | 881.6 | 37.6 | 35 | 32.7 | 56.8 | 186.3 | 0 / 0 / 15 | 13/15 |
| 64 × 2048 | 3,252.05 | 87.8 | 82.9 | 82.3 | 134.7 | 340.6 | 0 / 0 / 15 | 13/15 |
| 256 × 2048 | 13,229.55 | 283.6 | 284.4 | 286.1 | 441.2 | 645.1 | 0 / 0 / 15 | 15/15 |

### Individual misses

| Build | Run | Worker | Batch × width | Choice | CPU | Host | Auto | Above best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 1 | 3 | 256 × 128 | staged | 28.8 | 30.7 | 45.4 | 57.6% |
| First | 1 | 5 | 4 × 2048 | staged | 173 | 27.5 | 42.9 | 56.0% |
| First | 2 | 4 | 16 × 512 | staged | 31.2 | 21.9 | 40.5 | 84.9% |
| First | 2 | 5 | 4 × 2048 | staged | 176.9 | 27.6 | 46.6 | 68.8% |
| First | 3 | 3 | 16 × 512 | CPU | 28.8 | 21.8 | 26.7 | 22.5% |
| First | 3 | 5 | 4 × 2048 | staged | 175.4 | 27.4 | 46.2 | 68.6% |
| Control | 1 | 3 | 256 × 512 | staged | 465.8 | 77.95 | 90 | 15.5% |
| Control | 1 | 5 | 16 × 512 | CPU | 30.7 | 23.05 | 27.2 | 18.0% |
| Guarded | 1 | 1 | 16 × 512 | CPU | 28.9 | 21.85 | 27.3 | 24.9% |
| Guarded | 2 | 1 | 64 × 512 | staged | 115.6 | 32.2 | 49.3 | 53.1% |
| Guarded | 2 | 1 | 1 × 2048 | staged | 160.6 | 22.4 | 38.7 | 72.8% |
| Guarded | 2 | 3 | 64 × 2048 | staged | 3,606.2 | 93.8 | 104.7 | 11.6% |
| Guarded | 2 | 4 | 16 × 2048 | staged | 870.6 | 38.1 | 56.2 | 47.5% |
| Guarded | 3 | 1 | 1 × 2048 | staged | 159.5 | 22.4 | 38.9 | 73.7% |
| Guarded | 3 | 3 | 16 × 2048 | staged | 908.8 | 38.5 | 51.25 | 33.1% |
| Guarded | 3 | 3 | 64 × 2048 | staged | 3,362.2 | 88.5 | 105.7 | 19.4% |

## GPU timing

All figures are microseconds per prediction. Host includes transfers. Resident starts with device input and waits once per prediction. Queued divides each group of 50 by 50. Event p95 and resident p99 describe the guarded build.

| Workload | Previous host p95 | Host p95 | Previous resident p95 | Resident p95 | Event p95 | Resident p99 | Previous queued p95 | Queued p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 40.9 | 80.4 | 41.2 | 41.9 | 34.24 | 88.2 | 2.894 | 3.128 |
| 17 × 127 × 131 | 47.4 | 77.8 | 41.7 | 84.9 | 43.616 | 152.6 | 6.332 | 9.39 |
| 1 × 128 | 41.4 | 80 | 36.9 | 40.5 | 32.96 | 88.6 | 1.694 | 1.762 |
| 4 × 128 | 41.6 | 56.4 | 37.8 | 42.1 | 33.856 | 88.7 | 1.852 | 2.024 |
| 16 × 128 | 41.3 | 83.2 | 39 | 45.3 | 35.776 | 91.2 | 1.974 | 2.376 |
| 64 × 128 | 42.7 | 71.7 | 41.9 | 63.3 | 39.136 | 100.6 | 2.606 | 3.584 |
| 256 × 128 | 43.5 | 81 | 41.6 | 46 | 36.992 | 93 | 3.318 | 3.706 |
| 1 × 512 | 45.7 | 69.4 | 42.9 | 78.7 | 39.456 | 121.7 | 4.962 | 6.672 |
| 4 × 512 | 48.8 | 57.6 | 42.6 | 64.6 | 40.576 | 112.4 | 6.054 | 9.214 |
| 16 × 512 | 46.8 | 64.5 | 42.5 | 84 | 49.344 | 100.3 | 5.442 | 7.952 |
| 64 × 512 | 44.4 | 81.6 | 41.5 | 62.9 | 42.496 | 108.4 | 6.442 | 9.706 |
| 256 × 512 | 99.9 | 132.6 | 45.8 | 52.2 | 39.648 | 117.7 | 10.816 | 11.754 |
| 1 × 2048 | 44 | 55.1 | 44.7 | 54 | 39.104 | 115.8 | 8.36 | 13.034 |
| 4 × 2048 | 41.7 | 66.6 | 44.1 | 64.8 | 42.144 | 179.8 | 11.444 | 16.85 |
| 16 × 2048 | 50.1 | 88.1 | 46.8 | 55.4 | 40.96 | 157.9 | 14.996 | 17.608 |
| 64 × 2048 | 107.4 | 141.3 | 34.2 | 42.6 | 23.04 | 111.6 | 19.766 | 21.608 |
| 256 × 2048 | 325.5 | 465.2 | 51.8 | 58.6 | 42.592 | 274.2 | 41.756 | 51.706 |
| 1024 square | 507.8 | 580.8 | 61.3 | 63.7 | 50.656 | 273.4 | 51.782 | 58.618 |
| 4096 square | 6,809.4 | 7,354.5 | 2,070 | 2,595.5 | 2,534.56 | 3,395.2 | 1,862.282 | 2,256.984 |
| Demo | 41.9 | 80.4 | 41.2 | 73.8 | 36.384 | 146.5 | 3.316 | 4.392 |
| Three layers | 45.6 | 77.7 | 45.5 | 75.5 | 40.32 | 140.3 | 7.286 | 10.828 |
| Residual | 41.6 | 80.3 | 40.5 | 44.6 | 36.768 | 91.9 | 1.84 | 1.8 |

### Combined latency by mode

These percentiles pool workloads within each mode. Large products heavily influence them. The per-workload comparisons above determine the flags.

| Mode | Previous p95 | First p95 | Guarded p95 | Previous p99 | First p99 | Guarded p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 11,893.4 | 13,206.8 | 12,531.7 | 12,533.3 | 14,975.4 | 14,773.5 |
| host | 480.8 | 541.8 | 556.1 | 6,580.1 | 6,851.5 | 6,827.5 |
| queued | 49.228 | 55.146 | 56.276 | 1,847.29 | 1,914.634 | 1,966.398 |
| auto | 282.3 | 282.8 | 282.3 | 299.7 | 315.3 | 313.2 |
| resident | 116.6 | 215 | 222.1 | 1,932.6 | 2,024.2 | 2,028.4 |
| direct | 2,039.2 | 2,302.2 | 2,376.9 | 2,124.6 | 2,846.6 | 2,947.5 |

## Validation

Zig 0.17.1 passed 100/100 CUDA-enabled tests in debug and fast modes, 39/39 CPU-only tests in both modes and 39/39 on the baseline CPU target. The CUDA compile check and 22-case smoke run passed. Compute Sanitizer reported no errors or leaked bytes across 61 GPU tests and a separate three-second stress run. Python passed 127/127 tests on Windows and 127/127 on Ubuntu 24.04 under WSL2.

The January 2 [60-second run](v1.0-seven-smoke.jsonl) passed six checkpoints and offline verification with 456,328 CPU requests, 912,656 GPU requests, 114,082 automatic CPU requests, zero fallbacks and zero outstanding tracked bytes at teardown. Both [simulated loss](v1.0-seven-simulated.json) and [private context destruction](v1.0-seven-recovery.json) verified request isolation, CPU fallback and a CUDA restart. The [24-hour endurance result](AUTO95.md#full-day-validation) belongs to an earlier build. This revision has short endurance coverage only.

### Reproduce the checks

Run from a checkout that includes the saved evidence. The verifier pins all nine reference files, checks revision and environment, and rejects reused samples. Exit code 1 on an enforced review indicates a missed target. Invalid evidence returns 2.

```powershell
$files = 1..3 | ForEach-Object { "benchmarks/v1.0-seven-guard-$_.json" }
$revision = "6005c8c5c49ebf4ad2260038e71c1ed2cde7119b"
py -3.13 -B benchmarks/check_streak.py @files --revision $revision
py -3.13 -B benchmarks/review_seven.py @files --revision $revision --enforce
py -3.13 -B benchmarks/review_latency.py @files --enforce
py -3.13 -B benchmarks/auto_tails.py @files --require-all
py -3.13 -B benchmarks/width_tails.py @files --require-all
py -3.13 -B benchmarks/resident_tails.py @files --require-below-limit
```

For new samples use the [measured source](https://github.com/AIndian/zig-ml-compiler/tree/6005c8c5c49ebf4ad2260038e71c1ed2cde7119b) and run `python -B benchmarks/qualify.py fresh-1.json --processes 5 --release` three times with distinct names. Retain every run. The [qualification guide](../docs/QUALIFICATION.md#performance-qualification) describes hardware, scheduling and evidence requirements.
