# GPU p95 and normal scheduling

December 26, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/7fe8cd6) · [Previous build](WIDTH128.md) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

**Follow-up.** The [split-K report](RESIDENT.md) compares the remaining 256 × 2048 regression with this build in six more runs.

**Three of the four original regressions cleared.** Automatic dispatch passed **73/75, 75/75 and 74/75** trials under normal scheduling. All 15 shapes and both GPU throughput checks passed in every run. The final build matched the previous build's 222/225 total. It reduced pooled p95 on all four targets, with the largest improvement on queued residual inference.

**Release remains on hold.** Resident batch 256 at width 2048 still exceeds the original 69.08 µs limit in every run. Three workers account for most of the slow calls. A dedicated GPU run with synchronized host, device and clock traces is needed to distinguish runtime costs from shared desktop activity. This build has a short stress check. The [full-day run](V10.md#full-day-stress-test) covered an earlier build.

## Pooled p95

The first four rows are the original flags. [Replay](GPU_TAILS.md) is the older reference that identified them. [Width](WIDTH128.md) is the immediately preceding implementation. New is the final queue-enabled build. Each figure pools raw samples across all 15 workers of one revision, with no trimming. Wall time includes completion. The event columns measure the GPU stream. Values are µs per call.

| Workload | Mode | Replay | Width | New | vs width | New p99 | Width event | New event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | 101.100 | 116.900 | 58.300 | -50.1% | 187.000 | 96.096 | 52.928 |
| 1024 square | resident | 57.100 | 91.900 | 56.100 | -39.0% | 189.600 | 71.648 | 50.784 |
| 256 × 2048 | resident | 81.700 | 103.800 | 98.400 | -5.2% | 234.600 | 78.464 | 75.008 |
| Residual 16 × 128 | queued | 9.574 | 12.376 | 2.678 | -78.4% | 4.442 | 11.933 | 2.173 |
| 1 × 128 | queued | 11.302 | 14.460 | 2.032 | -85.9% | 4.010 | 13.852 | 1.849 |
| 4 × 128 | queued | 11.210 | 7.678 | 2.190 | -71.5% | 4.502 | 7.415 | 1.967 |
| 16 × 128 | queued | 13.040 | 13.868 | 2.372 | -82.9% | 4.850 | 13.613 | 2.117 |
| 64 × 128 | queued | 11.956 | 9.104 | 4.040 | -55.6% | 7.246 | 8.945 | 3.936 |

The 95th percentile (p95) is the value at or below which 95% of samples fall. Each direct or resident row includes 15,000 individual calls. Each queued row includes 300 group averages, each covering 50 API calls. The queue changes host submission overhead. Its p95 describes throughput over those groups and cannot predict how long one isolated request will take.

Relative to Width, pooled p95 fell for 48 of 68 GPU measurements and 11 of 15 automatic measurements. The remaining GPU measurements increased. Three automatic measurements increased and one was unchanged. The following table lists every pooled increase over 10%. None repeated in all three individual runs against Width.

| Workload | Mode | Before | After | Change |
| --- | ---: | ---: | ---: | ---: |
| tiny 3 × 5 | host | 59.800 | 99.200 | +65.9% |
| tiny 3 × 5 | queued | 8.906 | 10.702 | +20.2% |
| tiny 17 × 127 | queued | 10.398 | 13.104 | +26.0% |
| sweep 4 × 128 | auto | 0.700 | 0.900 | +28.6% |
| sweep 4 × 512 | host | 58.700 | 65.500 | +11.6% |
| sweep 1 × 2048 | queued | 13.514 | 15.268 | +13.0% |

## Original regression checks

The [comparison tool](compare_tails.py) separately pools five workers per run. Its reference is the median of three run statistics. A review flag requires all three new values to exceed that reference by more than 10% for p95 or 5% for the median. The tool found **zero** repeated regressions against Width and **one** against Replay. All entries below are wall p95 in µs. The reference columns use the median of the three run p95 values.

| Workload | Mode | Replay | Width | Run 1 | Run 2 | Run 3 | New median | vs width | Flag vs replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | 59.300 | 115.400 | 57.000 | 77.200 | 58.200 | 58.200 | -49.6% | No |
| 1024 square | resident | 57.100 | 80.700 | 55.200 | 56.200 | 56.200 | 56.200 | -30.4% | No |
| 256 × 2048 | resident | 62.800 | 102.000 | 93.700 | 99.000 | 98.600 | 98.600 | -3.3% | Yes |
| Residual 16 × 128 | queued | 8.802 | 12.236 | 2.206 | 2.986 | 2.228 | 2.228 | -81.8% | No |
| 1 × 128 | queued | 10.722 | 9.168 | 2.032 | 1.946 | 2.392 | 2.032 | -77.8% | No |
| 4 × 128 | queued | 8.478 | 7.564 | 2.272 | 2.190 | 1.940 | 2.190 | -71.0% | No |
| 16 × 128 | queued | 10.618 | 8.362 | 2.536 | 2.188 | 2.450 | 2.450 | -70.7% | No |
| 64 × 128 | queued | 11.690 | 9.104 | 4.032 | 4.084 | 3.152 | 4.032 | -55.7% | No |

The 1024-square direct path exceeded its original 65.23 µs limit in run 2. Both the resident square and the queued residual passed their original limits in all three runs. The earlier queued batch-4 slowdown also cleared.

### The remaining 256 × 2048 case

This product multiplies 256 rows of 2048 features by a 2048-square weight matrix. Data stays on the GPU. The pooled median fell from 59.0 to 56.9 µs against Width. The number of workers with p95 above 69.08 µs fell from six to three. Each final run still had one such worker, enough to move its p95. Of the 15,000 calls, 2,539 took longer than 69.08 µs, including 2,287 in the three workers below.

| Run | Worker | Candidate index | Wall median µs | Wall p95 µs | Event p95 µs | Calls over 69.08 µs | Other four worker p95 range µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0 | 76.45 | 118.4 | 90.240 | 506 | 57.4–59.3 |
| 2 | 2 | 2 | 79.70 | 140.3 | 97.088 | 895 | 57.3–58.0 |
| 3 | 1 | 2 | 79.70 | 126.6 | 96.992 | 886 | 57.5–59.3 |

Both selected configurations also appeared in workers below the limit. GPU event p95 increased along with wall p95. The [paired tests](#what-the-alternating-comparisons-show) favor the tuned implementation, but the full qualification run still exposes stalls. The aggregate improvement is insufficient to close this issue. Keep the original 62.8 µs reference and the 10% review threshold for the next candidate.

## What changed and what it costs

- **Residual fusion.** The [packed FP32 kernel](../src/cuda/dense128.ptx) computes `ReLU(XW + b) + X` in one launch. The original input is added after the activation. This avoids 8,192 bytes of request scratch at batch 16. Explicit device bytes for that case fell from 90,624 to 82,432. Median preparation fell from 719 to 661 µs. [Tests](../tests/dense128.zig) cover rounding against an FP64 reference, both operand orders, borrowed buffers and fallback for unsupported graphs.
- **Latency tuning.** The [cuBLASLt tuner](../src/cuda/tune.zig) checks up to four configurations and considers a workspace-free option when available. A finalist must come within 5% of the fastest median across bursts of eight launches. The tuner then uses three rotating windows of 40 single products per finalist, selecting the lowest median of the window p95s. This changed the grouped winner in 12 of 15 square and 4 of 15 rectangular preparations. Thirteen of 15 square preparations selected zero workspace. Median preparation rose from 14.82 to 42.50 ms for 1024 square and from 1.63 to 36.32 ms for 256 × 2048. Reuse the model to amortize the work. The 4096 throughput case retains grouped tuning. The automatic selector keeps its default heuristic.
- **Queued replay.** The [request API](../docs/CUDA.md#queuing-repeated-resident-calls) can submit eight consecutive resident kernels in one CUDA Graph launch. The first call launches immediately. Six groups of eight and one trailing call complete a 50-call group. [Launch tracing tests](../tests/dense128.zig) check the eight captured kernel nodes, submission count, operation order and handling of a failed launch. The queue was active on all 60 eligible dense rows and 15 residual rows. Median graph setup rose from 22.75 to 38.45 µs on those dense models and from 46.6 to 55.2 µs on residuals. Ordinary replay and single-call inference remain available.
- **Evidence checks.** The [collector](qualify.py) verifies dispatch, workspace budgets, finalist eligibility, p95 windows and selection. The [streak check](check_streak.py) rejects a policy change within a series. The [comparison tool](compare_tails.py) now shows pooled wall and event statistics alongside the original flags.

## What the alternating comparisons show

[Paired measurements](../docs/QUALIFICATION.md#paired-dispatch-checks) isolate one change at a time. Each comparison used five processes and 20 pairs per process, alternating which path ran first. Each block used 20 warmups and 1,000 measured calls. Both paths checked the full output. The table gives pooled wall and CUDA event p95 in µs per call. A win means the candidate’s block p95 was lower. The last column is the median percentage change within a pair. A few slow blocks can have a much larger impact on the pooled percentile.

| Change | Workload | Mode | Old wall | New wall | Old event | New event | Wins | Paired change |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused shortcut | 16 × 128 residual | host | 60.500 | 59.700 | 53.280 | 52.512 | 49/100 | +0.1% |
| Fused shortcut | 16 × 128 residual | resident | 39.800 | 38.700 | 31.808 | 30.976 | 77/100 | −6.4% |
| Fused shortcut | 16 × 128 residual | queued | 12.330 | 11.726 | 11.959 | 11.288 | 61/100 | −7.7% |
| One window | 1024 square | direct | 96.200 | 59.200 | 71.104 | 53.664 | 50/100 | −0.1% |
| One window | 1024 square | resident | 56.800 | 57.000 | 51.136 | 51.328 | 37/100 | +0.2% |
| One window | 256 × 2048 | resident | 61.300 | 60.400 | 55.360 | 55.072 | 80/100 | −3.0% |
| Three windows | 1024 square | direct | 96.100 | 77.700 | 71.296 | 54.048 | 75/100 | −1.5% |
| Three windows | 1024 square | resident | 74.300 | 56.900 | 51.904 | 51.040 | 77/100 | −0.9% |
| Three windows | 256 × 2048 | resident | 72.000 | 59.200 | 55.680 | 53.376 | 95/100 | −3.2% |
| Queued replay | 1 × 128 | queued | 15.566 | 3.140 | 15.042 | 2.604 | 99/100 | −73.6% |
| Queued replay | 4 × 128 | queued | 9.686 | 2.308 | 9.384 | 2.054 | 100/100 | −74.4% |
| Queued replay | 16 × 128 | queued | 13.556 | 3.436 | 13.132 | 2.609 | 98/100 | −70.5% |
| Queued replay | 64 × 128 | queued | 13.734 | 3.912 | 13.206 | 3.209 | 99/100 | −66.9% |
| Queued replay | 16 × 128 residual | queued | 9.204 | 2.356 | 8.895 | 2.177 | 99/100 | −71.7% |

The residual comparison uses graph replay on both paths, comparing a cuBLASLt product plus a separate add against the fused kernel. The tuning comparisons each start with the previous policy, grouped tuning for the square and the first heuristic for the rectangular product. The direct control calls cuBLASLt with the same selected algorithm and buffers used for resident replay on that path. The queue comparison uses one packed model and two requests. Only the candidate enables grouped submission.

Queued replay won 495 of 500 p95 comparisons. The paired changes for the large products were much smaller than some of their pooled differences. The tests ran on a shared display GPU. Scheduling, clock variation and other work can affect both paths. These comparisons support a substantial reduction in submission overhead for repeated packed calls. They do not establish a guaranteed latency bound for the larger products.

### Paired raw data

- [Fused shortcut source](https://github.com/AIndian/zig-ml-compiler/tree/7117d10) · [Process 1](v1.0-p95-pairs1.jsonl) · [Process 2](v1.0-p95-pairs2.jsonl) · [Process 3](v1.0-p95-pairs3.jsonl) · [Process 4](v1.0-p95-pairs4.jsonl) · [Process 5](v1.0-p95-pairs5.jsonl)
- [One window source](https://github.com/AIndian/zig-ml-compiler/tree/2e9cb3f) · [Process 1](v1.0-p95-latency1.jsonl) · [Process 2](v1.0-p95-latency2.jsonl) · [Process 3](v1.0-p95-latency3.jsonl) · [Process 4](v1.0-p95-latency4.jsonl) · [Process 5](v1.0-p95-latency5.jsonl)
- [Three windows source](https://github.com/AIndian/zig-ml-compiler/tree/bb310c4) · [Process 1](v1.0-p95w-latency1.jsonl) · [Process 2](v1.0-p95w-latency2.jsonl) · [Process 3](v1.0-p95w-latency3.jsonl) · [Process 4](v1.0-p95w-latency4.jsonl) · [Process 5](v1.0-p95w-latency5.jsonl)
- [Queued replay source](https://github.com/AIndian/zig-ml-compiler/tree/7fe8cd6) · [Process 1](v1.0-p95q-pairs1.jsonl) · [Process 2](v1.0-p95q-pairs2.jsonl) · [Process 3](v1.0-p95q-pairs3.jsonl) · [Process 4](v1.0-p95q-pairs4.jsonl) · [Process 5](v1.0-p95q-pairs5.jsonl)

## All qualification runs

Measurements used Windows 11, a Ryzen 7 9800X3D and a GeForce RTX 5090 with driver 621.47. Zig 0.17.1 compiled the FP32 worker in fast mode. Workers used all 16 logical CPUs and the normal priority class. No priority, affinity, clock or power settings were changed. GPU utilization at the start of final workers ranged from 1% to 37%.

Each matrix covered 22 workloads in five processes with 20 warmups and 1,000 timed calls per mode, totaling 520,000 calls. The final three runs contain 1,560,000 timed calls and 1,154,402,520 checked output elements at block boundaries. The peak process working set was 961,703,936 bytes. Peak explicit GPU allocations were 201,347,072 bytes. The two GPU columns show resident throughput as a percentage of direct cuBLASLt. Setup is median automatic calibration time in milliseconds.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Replay 1](v1.0-replay1.json) | 74/75 | 15/15 | 103.06% | 100.12% | 55.81 | Pass |
| [Replay 2](v1.0-replay2.json) | 73/75 | 15/15 | 102.95% | 100.30% | 55.94 | Pass |
| [Replay 3](v1.0-replay3.json) | 74/75 | 15/15 | 105.92% | 100.34% | 56.30 | Pass |
| [Width 1](v1.0-width1.json) | 75/75 | 15/15 | 105.39% | 100.27% | 56.45 | Pass |
| [Width 2](v1.0-width2.json) | 74/75 | 15/15 | 105.37% | 100.17% | 56.15 | Pass |
| [Width 3](v1.0-width3.json) | 73/75 | 15/15 | 104.12% | 100.51% | 56.27 | Pass |
| [Baseline reference](v1.0-p95-before.json) | 74/75 | 15/15 | 103.28% | 100.50% | 56.22 | Pass |
| [One window 1](v1.0-p951.json) | 75/75 | 15/15 | 104.69% | 100.19% | 56.07 | Pass |
| [One window 2](v1.0-p952.json) | 74/75 | 15/15 | 104.29% | 100.36% | 56.15 | Pass |
| [One window 3](v1.0-p953.json) | 72/75 | 15/15 | 104.35% | 100.35% | 56.31 | Pass |
| [Three windows 1](v1.0-p95w1.json) | 74/75 | 15/15 | 102.43% | 100.14% | 56.41 | Pass |
| [Three windows 2](v1.0-p95w2.json) | 74/75 | 15/15 | 103.11% | 100.21% | 55.92 | Pass |
| [Three windows 3](v1.0-p95w3.json) | 75/75 | 15/15 | 103.34% | 100.13% | 56.04 | Pass |
| [Queue 1](v1.0-p95q1.json) | 73/75 | 15/15 | 102.14% | 100.26% | 56.42 | Pass |
| [Queue 2](v1.0-p95q2.json) | 75/75 | 15/15 | 103.46% | 100.08% | 56.22 | Pass |
| [Queue 3](v1.0-p95q3.json) | 74/75 | 15/15 | 102.62% | 100.19% | 55.82 | Pass |

The [baseline](https://github.com/AIndian/zig-ml-compiler/tree/cdd8ed5) was a separate pre-change run. It never enters either historical three-run reference. The three engineering iterations below were measured independently. Every attempt is retained.

| Revision | Change | 1024 direct | 1024 resident | 256 × 2048 resident | Queued residual | Repeated p95 flags against Replay |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [7117d10](https://github.com/AIndian/zig-ml-compiler/tree/7117d10) | Fusion and one window | 109.4 | 78.4 | 98.5 | 8.538 | 1024 direct and 256 × 2048 resident |
| [bb310c4](https://github.com/AIndian/zig-ml-compiler/tree/bb310c4) | Three windows and workspace diversity | 77.1 | 76.8 | 97.4 | 14.180 | 256 × 2048 resident and batch-4 queued at width 128 |
| [7fe8cd6](https://github.com/AIndian/zig-ml-compiler/tree/7fe8cd6) | Queued replay | 58.3 | 56.1 | 98.4 | 2.678 | 256 × 2048 resident |

The four numeric columns above are pooled wall p95 in µs per call. The second iteration's batch-4 queued p95 reached 15.116 µs, up from 7.678 µs on Width. The queue reduced it to 2.190 µs.

## CPU and GPU performance

The following tables show the final three runs. Times are pooled wall medians in µs unless labeled otherwise. Previous refers to Width. Choices count CPU, direct host transfers and page-locked staging. The selector chose those paths 106, 61 and 58 times respectively. The benchmark compares actual automatic latency with the faster standalone backend for each worker and shape.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 23.10 | 0.30 | 0.40 | 0.40 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 128 | 0.60 | 0.70 | 23.30 | 0.60 | 0.90 | 0.90 | 15 / 0 / 0 | 15/15 | 14/15 |
| 16 | 128 | 2.00 | 2.40 | 24.10 | 2.00 | 2.20 | 2.30 | 15 / 0 / 0 | 15/15 | 15/15 |
| 64 | 128 | 8.20 | 10.10 | 34.90 | 8.10 | 8.90 | 9.40 | 15 / 0 / 0 | 15/15 | 15/15 |
| 256 | 128 | 27.20 | 28.30 | 117.30 | 27.20 | 31.80 | 34.70 | 15 / 0 / 0 | 15/15 | 15/15 |
| 1 | 512 | 4.70 | 6.40 | 26.00 | 4.70 | 5.40 | 7.20 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 512 | 7.80 | 7.50 | 27.60 | 7.80 | 8.90 | 10.60 | 15 / 0 / 0 | 14/15 | 14/15 |
| 16 | 512 | 21.50 | 28.70 | 33.20 | 21.40 | 45.10 | 91.40 | 0 / 15 / 0 | 14/15 | 15/15 |
| 64 | 512 | 96.10 | 115.30 | 117.30 | 90.60 | 138.00 | 229.50 | 1 / 0 / 14 | 15/15 | 15/15 |
| 256 | 512 | 147.50 | 460.70 | 193.80 | 148.20 | 211.80 | 310.80 | 0 / 0 / 15 | 15/15 | 15/15 |
| 1 | 2048 | 22.60 | 158.60 | 30.10 | 22.50 | 58.40 | 114.70 | 0 / 15 / 0 | 14/15 | 14/15 |
| 4 | 2048 | 26.80 | 172.60 | 35.50 | 26.90 | 40.20 | 70.60 | 0 / 15 / 0 | 15/15 | 15/15 |
| 16 | 2048 | 94.30 | 837.30 | 116.60 | 91.20 | 142.50 | 236.10 | 0 / 1 / 14 | 15/15 | 15/15 |
| 64 | 2048 | 152.60 | 3,145.90 | 196.30 | 151.60 | 217.20 | 328.10 | 0 / 0 / 15 | 15/15 | 15/15 |
| 256 | 2048 | 398.60 | 12,128.60 | 423.20 | 402.20 | 500.90 | 652.20 | 0 / 15 / 0 | 15/15 | 15/15 |

### Automatic trials over the limit

Excess is the percentage by which automatic latency exceeded the faster standalone median. The limit is 10%. All three misses used the faster backend in isolation.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 512 | CPU | 7.40 | 42.85 | 8.70 | 17.6% |
| 1 | 5 | 4 | 128 | CPU | 0.70 | 23.25 | 0.90 | 28.6% |
| 3 | 1 | 1 | 2048 | direct | 159.00 | 29.90 | 60.60 | 102.7% |

### Additional workloads

First CPU and first host are medians of the first predictions, independent of model preparation. Event measures the resident stream. Queued is wall time per call averaged over each 50-call sample. Rows per second uses mean resident wall time. The 4096 CPU product was checked once per process outside the sustained GPU measurements.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 1.10 | 90.60 | 0.02 | 32.70 | 13.00 | 7.23 | 6.64 | 39.20 | 62.70 | 157,607 |
| 17 × 127 × 131 | 6.80 | 111.60 | 4.00 | 27.20 | 15.70 | 10.72 | 8.02 | 45.80 | 86.60 | 720,772 |
| 1024 square | 11,507.00 | 818.60 | 9,297.40 | 649.30 | 54.10 | 49.38 | 45.25 | 56.10 | 189.60 | 18,003,712 |
| 4096 square | 845,152.20 | 11,260.20 | First only | 9,976.30 | 1,776.45 | 1,770.11 | 1,855.90 | 2,288.50 | 2,533.40 | 2,194,848 |
| Demo | 1.60 | 130.50 | 0.01 | 24.10 | 13.40 | 8.48 | 6.77 | 39.00 | 82.50 | 102,478 |
| Three layers | 13.00 | 72.10 | 7.20 | 29.30 | 17.60 | 12.61 | 9.73 | 44.50 | 84.10 | 662,301 |
| Residual | 6.80 | 45.60 | 2.70 | 26.90 | 12.20 | 6.62 | 1.75 | 41.30 | 75.70 | 816,375 |

## Correctness and recovery

- CUDA-enabled Zig tests passed 74/74 in debug and fast modes. CPU-only passed 36/36 in both modes and on the baseline CPU target. Formatting and all 12 CUDA compilation steps passed. Python passed 62 tests on Windows and 62 in Ubuntu 24.04 under WSL.
- Compute Sanitizer passed all 38 device tests and a three-second stress check with zero reported errors or leaks. The stress check verified 64,962,000 output values.
- Both [simulated loss](v1.0-p95-simulated.json) and [destruction of a private CUDA context](v1.0-p95-recovery.json) passed isolation, CPU fallback and fresh-process CUDA restart checks.
- The [60-second stress log](v1.0-p95-smoke.jsonl) passed six checkpoints and offline verification. It covers 452,408 CPU requests, 904,816 GPU requests and 13,606,170,600 checked values. Of 452,408 packed GPU requests, 113,102 used the fused residual path. Warmed process high-water growth was 278,528 bytes. The stress worker uses ordinary dispatch and single graph replay. The queue has separate launch-count and benchmark coverage.

## Recheck the evidence

Use the [qualification guide](../docs/QUALIFICATION.md) for fresh runs and command-line options. The following commands read committed files. The final command returns exit code 1 for the outstanding regression. The first two return zero.

```sh
python -B benchmarks/check_streak.py --revision 7fe8cd62e7713a4696480c7d6fc211039eb76c96 benchmarks/v1.0-p95q1.json benchmarks/v1.0-p95q2.json benchmarks/v1.0-p95q3.json
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-width1.json benchmarks/v1.0-width2.json benchmarks/v1.0-width3.json --after benchmarks/v1.0-p95q1.json benchmarks/v1.0-p95q2.json benchmarks/v1.0-p95q3.json --enforce
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-replay1.json benchmarks/v1.0-replay2.json benchmarks/v1.0-replay3.json --after benchmarks/v1.0-p95q1.json benchmarks/v1.0-p95q2.json benchmarks/v1.0-p95q3.json --enforce
```
