# Width-128 GPU latency

December 25, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/6df8df4) · [Earlier regressions](GPU_TAILS.md#new-regressions) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

See the [follow-up measurements](POOLED_P95.md) for the four GPU regressions, pooled percentiles and paired tests of the next build.

**The three targeted GPU timings cleared the repeated-regression check.** The median of the three per-run measurements fell 14.5% for queued p95 at batch 1, 21.2% for queued p95 at batch 16 and 25.5% for host median at batch 64. Automatic dispatch passed **75/75, 74/75 and 73/75** trials under normal scheduling. All three runs passed both large GPU throughput checks.

**Production remains on hold.** Each target exceeded its original limit in one run. Pooling all samples gives worse queued p95 at both small batches. Four other GPU timings also regressed relative to the last series. Those findings warrant dedicated-hardware investigation before release.

## Three targeted regressions

The [roadmap](../ROADMAP.md#measurement-and-release-criteria) calls for a review when a slowdown above 5% in the median or 10% in p95 persists through two reruns. [Steady](CONSISTENCY.md) is the original baseline. [Replay](GPU_TAILS.md) is the build that triggered the three flags. For each statistic, pool the five workers in a run and take the median of the three run values for each build. All times below are in microseconds per call.

| Batch | Mode | Metric | Steady | Replay | Run 1 | Run 2 | Run 3 | New median | vs replay | vs steady |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | queued | p95 | 8.904 | 10.722 | 9.168 | 15.536 | 7.530 | 9.168 | -14.5% | +3.0% |
| 16 | queued | p95 | 8.566 | 10.618 | 6.834 | 8.362 | 15.080 | 8.362 | -21.2% | -2.4% |
| 64 | host | median | 33.350 | 40.400 | 29.800 | 38.800 | 30.100 | 30.100 | -25.5% | -9.7% |


The original limits are 9.7944 µs, 9.4226 µs and 35.0175 µs in table order. Each statistic came in below its limit in two of three runs. No sample was removed or clipped. Queued p95 is the 95th percentile of group averages. Each group contains 50 complete launches using the same resident input. Host timing covers one prediction with upload, computation, download and completion.

### Where stalls remain

CUDA event columns use the same three-run aggregation as above. The pooled wall columns instead combine all 15 workers before computing the statistic. Each queued case contributes 300 group averages. The host case contributes 15,000 individual calls. Previous refers to Replay.

| Batch | Mode | Metric | Previous event | New event | Previous pooled wall | New pooled wall | New pooled p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | queued | p95 | 10.223 | 8.783 | 11.302 | 14.460 | 16.386 |
| 16 | queued | p95 | 10.512 | 8.245 | 13.040 | 13.868 | 15.256 |
| 64 | host | median | 25.760 | 21.984 | 39.800 | 33.200 | 141.700 |


- In run 2, worker 1 accounted for 20 of the 22 batch-1 groups above the original limit. Its wall median was 14.936 µs and its event median was 14.281 µs.
- In run 3, worker 5 accounted for 20 of the 22 batch-16 groups above the original limit. Its wall and event medians were 14.459 and 13.951 µs.
- At batch 64 in run 2, worker 2 had a host median of 47.7 µs. The other four workers ranged from 28.65 to 30.05 µs. A cluster of slow calls can shift the overall median even when most worker medians improve.

The two slow queued workers each contributed more than 5% of their workload's pooled samples. The increase appears in the CUDA stream timings too. The measurements cannot distinguish GPU scheduling, clock changes or other activity on this display GPU.

## How the kernel works

[Zig preparation](../src/cuda.zig) packs the 128 × 128 FP32 weight matrix once. The temporary host copy includes 128 bias values and takes 66,048 bytes. The packed layout replaces the original device copy and requires zero matrix workspace. In the [GPU kernel](../src/cuda/dense128.ptx) each 32-thread warp computes four columns. Eight threads cooperate on each dot product. Three shuffle steps combine the partial sums, then the kernel adds bias and applies ReLU. This keeps FP32 arithmetic and changes the summation order.

[Dispatch](../src/cuda/gemm.zig) uses this layout only for an eligible single layer with 1–64 input rows. The 60 eligible trials across batches 1, 4, 16 and 64 all recorded the packed kernel for both explicit GPU execution and the automatic GPU candidate. The selector ultimately chose CPU for all of them. Batch 256, residual graphs, tuning and FP16 retain the library path. See the [eligibility, accuracy and opt-out guide](../docs/CUDA.md#small-128-wide-dense-layers).

For these 60 trials, median model and request preparation increased from 344.25 to 540.55 µs. The first uncaptured host prediction fell from 57.45 to 42.95 µs and graph setup fell from 30.40 to 22.75 µs. Reuse the prepared model to amortize setup. The CPU kernels, timing order, 20 warmups, 1,000 measured calls, group sizes, event recording, waits and performance thresholds were unchanged.

## Paired kernel comparison

The [same-day diagnostic](v1.0-width-before.jsonl) on [the previous checkout](https://github.com/AIndian/zig-ml-compiler/tree/2c37cb2) recorded replay values of 9.578, 11.374 and 42.1 µs for the three targets. It used a different procedure from the release matrix and is kept separate.

The new [paired worker](../src/replay_pairs.zig) alternates cuBLASLt and the packed kernel with graph replay enabled for both. Both receive the same parameters, inputs and host buffers. Twenty pairs per case in each of five processes give 100 comparisons per case and 600,000 measured calls. [Process 1](v1.0-width-pairs.jsonl) ran before the three matrices. [Process 2](v1.0-width-pairs2.jsonl), [process 3](v1.0-width-pairs3.jsonl), [process 4](v1.0-width-pairs4.jsonl) and [process 5](v1.0-width-pairs5.jsonl) ran afterward.

| Batch | Mode | Metric | cuBLASLt pooled µs | Packed pooled µs | Faster pairs | Median paired change |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Queued | p95 | 12.690 | 11.486 | 70/100 | −12.9% |
| 16 | Queued | p95 | 13.942 | 15.190 | 62/100 | −15.5% |
| 64 | Host | Median | 33.000 | 34.300 | 71/100 | −7.7% |

Within each pair, divide the packed statistic by the cuBLASLt statistic and subtract one. The median paired change favors the packed implementation for all three cases. Across pooled calls, the batch-16 p95 and batch-64 median are worse. Keep these results separate from the release matrix and consider both outcomes when choosing a kernel for latency-sensitive deployments.

## Release checks and raw data

A trial passes when the automatic median is at most 1.10 times the faster of the explicit CPU and host GPU medians in that trial. Each run requires 70/75 trials and 14/15 shape medians. The GPU columns report resident throughput as a percentage of direct tuned cuBLASLt for each square product. Both must reach 90%. Setup is median automatic initialization time in milliseconds on a cache miss.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Steady 1](v1.0-steady1.json) | 74/75 | 15/15 | 99.34% | 100.65% | 62.06 | Pass |
| [Steady 2](v1.0-steady2.json) | 74/75 | 15/15 | 97.34% | 100.23% | 62.30 | Pass |
| [Steady 3](v1.0-steady3.json) | 71/75 | 15/15 | 95.49% | 100.53% | 62.21 | Pass |
| [Replay 1](v1.0-replay1.json) | 74/75 | 15/15 | 103.06% | 100.12% | 55.81 | Pass |
| [Replay 2](v1.0-replay2.json) | 73/75 | 15/15 | 102.95% | 100.30% | 55.94 | Pass |
| [Replay 3](v1.0-replay3.json) | 74/75 | 15/15 | 105.92% | 100.34% | 56.30 | Pass |
| [Width 1](v1.0-width1.json) | 75/75 | 15/15 | 105.39% | 100.27% | 56.45 | Pass |
| [Width 2](v1.0-width2.json) | 74/75 | 15/15 | 105.37% | 100.17% | 56.15 | Pass |
| [Width 3](v1.0-width3.json) | 73/75 | 15/15 | 104.12% | 100.51% | 56.27 | Pass |

The new build passed **222/225** trials (98.7%), up from 221/225. All 75 width-128 trials passed. Each run rotated 22 workloads across five fresh processes for a total of **1,560,000 timed calls**. Block-ending checks covered 1,154,402,520 output elements. Peak working set was 961,769,472 bytes. Peak explicit GPU buffers were 201,347,072 bytes excluding library and driver state.

Windows 11 build 26300, Ryzen 7 9800X3D, RTX 5090, driver 621.47, CUDA runtime API 13050, cuBLASLt 130800, Zig 0.17.1 fast, FP32. All 15 workers started with priority class 32 and matching process and system masks of 65535, giving access to all 16 logical CPUs. GPU utilization snapshots at worker startup ranged from 1% to 37%. No priority or affinity adjustments were made to the latency trials.

## Remaining performance review

The [broad comparison](compare_tails.py) against Replay still returns exit code 1 with `--enforce`. The table includes every wall-time regression that repeated across all three runs. All are p95. None of these workloads use the packed kernel. The residual network has 128 features but includes a second operation. The 1024-square direct control bypasses the runtime's graph dispatch entirely.

| Workload | Mode | Metric | Prior 1 | Prior 2 | Prior 3 | New 1 | New 2 | New 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 2048 | resident | p95 | 60.30 | 62.80 | 99.90 | 115.70 | 100.60 | 102.00 |
| 1024 square | resident | p95 | 57.10 | 57.30 | 57.10 | 74.70 | 80.70 | 98.80 |
| 1024 square | direct | p95 | 59.30 | 59.30 | 118.30 | 114.40 | 121.20 | 115.40 |
| Residual | queued | p95 | 8.50 | 10.91 | 8.80 | 12.87 | 12.24 | 11.36 |

Relative to Replay, resident p95 increased 62.4% at batch 256, width 2048 and 41.3% at 1024 square. Direct 1024-square p95 rose 94.6% and queued residual p95 rose 39.0%. Only the direct 1024-square and 256 × 2048 resident increases repeated against Steady. Investigate these paths on an isolated GPU with host and device traces. Passing throughput checks does not guarantee stable tail latency.

### Automatic latency misses

Times are medians in µs. Excess is relative to the faster explicit path.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | 4 | 512 | CPU | 8.90 | 27.30 | 10.20 | 14.6% |
| 3 | 1 | 1 | 2048 | direct | 161.20 | 32.10 | 57.30 | 78.5% |
| 3 | 5 | 16 | 512 | direct | 28.60 | 30.85 | 44.90 | 57.0% |

The first miss used CPU. At batch 1, width 2048, direct CUDA measured 22.5 µs in confirmation and 57.3 µs on held-out data. At batch 16, width 512, direct CUDA won confirmation at 21.3 µs against 28.8 µs for CPU, then ran slower than both explicit paths on the held-out input.

### Batch sweep

Times are pooled wall medians in µs unless labeled p95 or p99. Previous is the Replay series. Choice counts report CPU, direct CUDA transfers and staged CUDA transfers. Pass counts use each process separately.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 25.30 | 0.30 | 0.40 | 0.40 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 128 | 0.60 | 0.70 | 23.30 | 0.60 | 0.70 | 0.80 | 15 / 0 / 0 | 15/15 | 15/15 |
| 16 | 128 | 2.10 | 2.40 | 24.30 | 2.00 | 2.30 | 2.40 | 15 / 0 / 0 | 15/15 | 15/15 |
| 64 | 128 | 8.00 | 10.20 | 33.20 | 8.20 | 9.10 | 12.00 | 15 / 0 / 0 | 14/15 | 15/15 |
| 256 | 128 | 27.60 | 28.30 | 117.20 | 27.20 | 31.50 | 35.30 | 15 / 0 / 0 | 15/15 | 15/15 |
| 1 | 512 | 4.70 | 6.50 | 26.30 | 4.70 | 5.60 | 7.70 | 15 / 0 / 0 | 15/15 | 15/15 |
| 4 | 512 | 7.80 | 7.60 | 27.50 | 7.80 | 10.30 | 12.30 | 15 / 0 / 0 | 14/15 | 14/15 |
| 16 | 512 | 21.50 | 28.70 | 32.70 | 21.50 | 55.30 | 106.10 | 1 / 14 / 0 | 15/15 | 14/15 |
| 64 | 512 | 90.90 | 115.50 | 117.70 | 96.10 | 142.50 | 229.40 | 1 / 0 / 14 | 15/15 | 15/15 |
| 256 | 512 | 148.00 | 462.30 | 192.60 | 147.50 | 218.00 | 323.50 | 0 / 0 / 15 | 15/15 | 15/15 |
| 1 | 2048 | 22.50 | 160.90 | 30.20 | 22.60 | 57.10 | 109.00 | 0 / 15 / 0 | 14/15 | 14/15 |
| 4 | 2048 | 27.10 | 172.50 | 37.80 | 26.80 | 43.30 | 87.00 | 0 / 15 / 0 | 14/15 | 15/15 |
| 16 | 2048 | 91.00 | 847.10 | 116.90 | 94.30 | 145.50 | 249.00 | 0 / 0 / 15 | 15/15 | 15/15 |
| 64 | 2048 | 151.30 | 3,144.90 | 198.00 | 152.60 | 226.60 | 346.10 | 0 / 0 / 15 | 15/15 | 15/15 |
| 256 | 2048 | 399.70 | 12,098.55 | 423.20 | 398.60 | 504.50 | 657.70 | 0 / 15 / 0 | 15/15 | 15/15 |

### Other workloads

First calls are separate from warmed timings. Times are in µs. The 4096-square CPU product runs once per process. Event time covers resident GPU work. Resident rows per second divide the number of rows by the mean wall time in seconds.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 2.10 | 103.10 | 0.02 | 25.30 | 13.00 | 7.23 | 6.38 | 37.00 | 64.40 | 161,798 |
| 17 × 127 × 131 | 7.80 | 95.60 | 4.00 | 27.35 | 15.70 | 10.78 | 7.92 | 42.70 | 68.90 | 763,335 |
| 1024 square | 11,538.20 | 886.30 | 9,393.25 | 645.60 | 54.20 | 49.44 | 43.59 | 91.90 | 255.40 | 16,673,241 |
| 4096 square | 835,663.90 | 11,301.70 | First only | 9,983.90 | 1,777.40 | 1,770.59 | 1,858.30 | 2,307.80 | 2,523.10 | 2,192,628 |
| Demo | 2.90 | 124.80 | 0.01 | 25.00 | 13.50 | 8.51 | 6.86 | 39.80 | 84.60 | 100,719 |
| Three layers | 12.10 | 75.70 | 7.30 | 28.90 | 17.50 | 12.61 | 10.07 | 48.80 | 94.80 | 631,057 |
| Residual | 5.70 | 62.00 | 2.80 | 33.70 | 14.20 | 8.80 | 7.23 | 44.90 | 72.40 | 747,780 |

## Correctness and production checks

- Windows passed 70/70 CUDA-enabled and 36/36 CPU-only Zig tests in debug and fast modes. A fast CPU build targeting the baseline instruction set passed 36/36. Windows and Ubuntu 24.04 under WSL2 passed 50/50 Python tests each.
- [Integration tests](../tests/dense128.zig) check all outputs against a double-precision reference for batches 1, 7, 16 and 64 with changing inputs. They cover ineligible shapes and operations, opting out, unavailable PTX compilation and stale cached choices. Compute Sanitizer reported zero errors and leaked bytes for 34 CUDA tests and a three-second stress run.
- The [60-second mixed workload](v1.0-width-smoke.jsonl) passed six checkpoints over eight shapes, with 464,448 CPU and 928,896 GPU requests. The GPU count includes 348,336 packed-kernel calls. The worker checked 13,968,273,600 output elements. Peak working set grew by 122,880 bytes after warmup. Teardown reported zero outstanding tracked bytes and zero fallbacks.
- Both [simulated loss](v1.0-width-simulated.json) and [destruction of a drained private CUDA context](v1.0-width-recovery.json) verified request isolation, CPU fallback and restart. They do not exercise physical device loss or destruction during an in-flight call.
- The [earlier 24-hour run](V10.md#full-day-stress-test) predates this kernel. Release still needs dedicated-host timing review, full-day testing on the candidate, recovery qualification and approved production signing.

## Reproduce

Use the [procedure](../docs/QUALIFICATION.md#performance-qualification) to collect new matrices. The following commands replay the recorded evidence. The two broad comparisons print every repeated slowdown. Add `--all` to inspect the three targeted statistics and `--enforce` to return a nonzero status for the remaining flags.

```sh
python -B benchmarks/check_streak.py --revision 6df8df41efa70988559f31964ef96d8e0355f4f8 benchmarks/v1.0-width1.json benchmarks/v1.0-width2.json benchmarks/v1.0-width3.json
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-steady1.json benchmarks/v1.0-steady2.json benchmarks/v1.0-steady3.json --after benchmarks/v1.0-width1.json benchmarks/v1.0-width2.json benchmarks/v1.0-width3.json
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-replay1.json benchmarks/v1.0-replay2.json benchmarks/v1.0-replay3.json --after benchmarks/v1.0-width1.json benchmarks/v1.0-width2.json benchmarks/v1.0-width3.json
python -B benchmarks/replay_pairs.py --dense128 benchmarks/v1.0-width-pairs.jsonl benchmarks/v1.0-width-pairs2.jsonl benchmarks/v1.0-width-pairs3.jsonl benchmarks/v1.0-width-pairs4.jsonl benchmarks/v1.0-width-pairs5.jsonl
python -B scripts/soak.py benchmarks/v1.0-width-smoke.jsonl --verify
```
