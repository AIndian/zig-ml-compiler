# Resident GPU latency at batch 256, width 2048

December 26, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/749387e) · [Previous measurements](POOLED_P95.md) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

**Follow-up.** The [adaptive submission report](EVENTS.md) records six subsequent runs that each met the strict 69.08 µs target.

**Automatic dispatch passed all six runs. The resident p95 regression remains open.** The new build passed 448 of 450 latency trials under normal scheduling, with at least 73 of 75 in each run. Every run passed all 15 shape medians and both GPU throughput targets.

For a request whose inputs are already on the GPU, the 95th percentile of elapsed time fell from **98.4 to 76.3 µs** across the full sets of measurements, a 22.5% improvement. In a separate alternating test the new configuration won 94 of 100 comparisons and reduced pooled p95 from **71.9 to 53.8 µs**. The full workload still saw bursts of slow calls. All three confirmation runs exceeded the original 69.08 µs review limit. Keep production release on hold.

## What changed

A 256 × 2048 input times a 2048 × 2048 weight matrix produces only 32 tiles of size 128 × 128. [Split-K](../docs/CUDA.md#split-k-for-wide-products) lets four groups work on different parts of each dot product in parallel. cuBLASLt combines the four FP32 results before bias and ReLU. The [tuner](../src/cuda/tune.zig) offers this configuration only for eligible wide FP32 products with latency tuning enabled. It checks library support, numerical agreement and memory use before comparing speed. Ordinary automatic selection, the four-candidate limit, the 5% throughput cutoff, the single-call timing method and the scheduling rules are unchanged.

All 30 workers selected the new configuration. The 256 × 2048 case was the only eligible workload. Median preparation time for that case fell from 36.32 to 21.03 ms. The tradeoff is workspace per live request, which grew from 256 bytes to 8 MiB. Explicit GPU allocations for the case grew from 41,959,936 to 50,348,288 bytes. Set `.split_k = false` to retain the original search. A tighter workspace limit or unavailable optional library functions also leave the original candidates in place.

## Same-process comparison

Five independent processes prepared the same model twice with latency tuning enabled. Only the second model could try the additional candidate. All five selected it. Each process ran 20 pairs, alternating which model went first. Each block used 20 warmups and 1,000 timed single replays. The [worker](../src/replay_pairs.zig) recorded CUDA events, waited for completion and checked the output after every block. Each side has 100,000 measured calls.

| Metric in µs | Wall off | Wall on | Event off | Event on | Pairs faster | Median paired change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median | 56.800 | 51.000 | 51.840 | 46.176 | 100/100 | −9.7% |
| p95 | 71.900 | 53.800 | 53.856 | 47.840 | 94/100 | −10.0% |

The four timing columns pool individual calls. The last column takes the median of 100 within-pair percentage changes. Pairing limits drift between measurements. It cannot predict how often a stall will occur over an entire qualification run. Raw pairs are available for [process 1](v1.0-resident-pairs1.jsonl), [2](v1.0-resident-pairs2.jsonl), [3](v1.0-resident-pairs3.jsonl), [4](v1.0-resident-pairs4.jsonl) and [5](v1.0-resident-pairs5.jsonl).

## Resident latency across the full workload

[Replay](GPU_TAILS.md) supplied the original three wall p95 values of 60.3, 62.8 and 99.9 µs. The [comparison](compare_tails.py) flags a regression when **all three** new p95 values exceed 110% of the earlier median, or 69.08 µs. [Queue](POOLED_P95.md) was the previous implementation. Its three p95 values were 93.7, 99.0 and 98.6 µs. Baseline is a fresh run before the change at [d04d9bb](https://github.com/AIndian/zig-ml-compiler/tree/d04d9bb). Its 59.3 µs p95 shows why one quiet run cannot establish a fix.

Each run pools five workers. Each series pools three runs. The final row combines all 30,000 new samples without trimming. Wall time includes submission and completion. Event time covers the CUDA stream. Gap p95 is the 95th percentile of each call’s wall time minus its event time. Wall over counts calls above 69.08 µs. Both over counts the subset with event time also above that value. Longest counts consecutive slow wall times within one worker. Timings are in µs.

| Series or run | Wall median | Wall p95 | Wall p99 | Event p95 | Gap p95 | Wall over | Both over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 58.300 | 81.700 | 265.800 | 57.632 | 9.012 | 1118/15000 | 610 | 61 |
| Queue | 56.900 | 98.400 | 234.600 | 75.008 | 27.292 | 2539/15000 | 1209 | 56 |
| Baseline | 57.100 | 59.300 | 223.300 | 54.464 | 5.188 | 107/5000 | 68 | 2 |
| Run 1 | 52.000 | 84.000 | 265.900 | 68.768 | 27.308 | 820/5000 | 221 | 23 |
| Run 2 | 51.000 | 52.500 | 176.800 | 47.552 | 5.216 | 59/5000 | 48 | 2 |
| Run 3 | 51.000 | 52.900 | 243.900 | 47.680 | 5.200 | 94/5000 | 72 | 2 |
| Run 4 | 52.000 | 94.300 | 224.700 | 69.888 | 29.384 | 1663/5000 | 371 | 24 |
| Run 5 | 51.800 | 75.900 | 172.900 | 68.800 | 27.448 | 879/5000 | 224 | 30 |
| Run 6 | 51.900 | 92.800 | 206.300 | 69.216 | 29.640 | 1162/5000 | 270 | 23 |
| First three | 51.200 | 73.000 | 239.500 | 49.120 | 7.144 | 973/15000 | 341 | 23 |
| Confirmation | 51.900 | 93.200 | 207.500 | 69.440 | 28.012 | 3704/15000 | 865 | 30 |
| All six | 51.800 | 76.300 | 226.300 | 68.416 | 27.332 | 4677/30000 | 1206 | 30 |

Runs 2 and 3 cleared the limit, so the first series cleared the repeated check for this case. Runs 4–6 all missed it. The pooled result improved against Queue in both series, yet the confirmation still exceeded Replay’s pooled 81.7 µs. The two decisions are reported separately.

Eight workers accounted for **4,384 of 4,677** slow calls. In the other 22 workers wall p95 was 52.3–53.6 µs. On 3,471 slow calls the CUDA event time was within the limit. Host submission, synchronization and scheduling can all affect the difference. These timings do not identify the underlying driver or operating system cause. The [worker report](resident_tails.py) reproduces the counts for each process.

## Checking submission and completion

Two separate exploratory probes timed the start event, graph launch, end event and completion wait on the same resident shape. Each rotated the order of 1,000-call blocks after 20 warmups, verified the output and used the split-K configuration. Each method ran once per round. Compare methods within each probe because conditions differed between probes. These extra timestamps are outside qualification.

| Probe | Method | Calls | Wall median µs | Wall p95 µs | Event p95 µs | Wall over |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Events | Ordinary event recording | 60,000 | 51.7 | 54.0 | 48.192 | 1,796 |
| Events | Both events inside the graph | 60,000 | 51.3 | 73.0 | 48.672 | 4,201 |
| Waits | Wait for final event | 90,000 | 52.1 | 93.6 | 69.792 | 21,214 |
| Waits | Up to 64 event queries then wait | 90,000 | 52.2 | 94.5 | 70.048 | 27,390 |
| Waits | Wait for the stream | 90,000 | 52.1 | 93.8 | 69.856 | 22,031 |

In the ordinary event-wait control of the second probe, median time spent recording the start event went from 2.8 µs on calls within the limit to 24.5 µs on slow calls. Recording the final event went from 2.7 to 22.2 µs. Median completion wait went from 42.2 to 40.0 µs. The slow calls already accumulated extra time during submission. Neither alternative wait improved p95. The runtime keeps the original events and completion wait.

The [phase samples](v1.0-resident-phases.jsonl) contain one block per line in collection order. Sum the first four durations per call for wall time. The fifth records CUDA event time, which overlaps host execution. Embedded events use zero for the two separate record calls. The probe names are `events` and `waits`. Method `normal` is the local control for each. `embedded`, `poll` and `stream` correspond to the other rows above.

## CPU and GPU qualification

Windows 11, Ryzen 7 9800X3D, GeForce RTX 5090, driver 621.47 and Zig 0.17.1 in fast mode. Every worker used normal process priority and had all 16 logical CPUs available. Clock, power and affinity settings stayed unchanged. GPU utilization snapshots before workers ranged from 1% to 68% on this shared desktop. These snapshots do not measure load during a particular call.

Each matrix covered 22 workloads with five processes, 20 warmups and 1,000 timed calls per mode. The six new matrices contain 3,120,000 timed calls and 2,308,805,040 output values checked at block boundaries. The peak process working set was 961,744,896 bytes and peak explicit GPU allocation was 201,347,072 bytes.

The [release performance check](check_streak.py) requires at least 70/75 automatic trials, 14/15 shape medians and 90% of tuned direct cuBLASLt throughput on both square products in each run. GPU columns show the median throughput ratio across workers. Setup is median automatic calibration time. These checks are separate from the regression review.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Replay 1](v1.0-replay1.json) | 74/75 | 15/15 | 103.06% | 100.12% | 55.81 | Pass |
| [Replay 2](v1.0-replay2.json) | 73/75 | 15/15 | 102.95% | 100.30% | 55.94 | Pass |
| [Replay 3](v1.0-replay3.json) | 74/75 | 15/15 | 105.92% | 100.34% | 56.30 | Pass |
| [Queue 1](v1.0-p95q1.json) | 73/75 | 15/15 | 102.14% | 100.26% | 56.42 | Pass |
| [Queue 2](v1.0-p95q2.json) | 75/75 | 15/15 | 103.46% | 100.08% | 56.22 | Pass |
| [Queue 3](v1.0-p95q3.json) | 74/75 | 15/15 | 102.62% | 100.19% | 55.82 | Pass |
| [Fresh baseline](v1.0-resident-before.json) | 75/75 | 15/15 | 101.05% | 100.48% | 56.27 | Pass |
| [Split-K 1](v1.0-resident1.json) | 75/75 | 15/15 | 102.67% | 100.37% | 56.26 | Pass |
| [Split-K 2](v1.0-resident2.json) | 75/75 | 15/15 | 105.12% | 100.31% | 56.11 | Pass |
| [Split-K 3](v1.0-resident3.json) | 75/75 | 15/15 | 102.52% | 100.46% | 56.32 | Pass |
| [Confirmation 4](v1.0-resident-confirm1.json) | 75/75 | 15/15 | 103.50% | 100.45% | 56.50 | Pass |
| [Confirmation 5](v1.0-resident-confirm2.json) | 73/75 | 15/15 | 102.19% | 100.23% | 55.92 | Pass |
| [Confirmation 6](v1.0-resident-confirm3.json) | 75/75 | 15/15 | 101.07% | 99.79% | 56.50 | Pass |

### Automatic dispatch

All timings below are in µs. CPU, host GPU and automatic columns show median wall latency. The previous columns cover Queue’s 15 workers. The new columns cover all 30 workers. A trial passes when the observed automatic median is within 10% of the faster eligible host path. The three counts describe selections of CPU, direct host transfers and staged GPU transfers.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 29.20 | 0.30 | 0.40 | 0.60 | 30 / 0 / 0 | 15/15 | 29/30 |
| 4 | 128 | 0.60 | 0.70 | 25.30 | 0.60 | 0.70 | 0.80 | 30 / 0 / 0 | 14/15 | 30/30 |
| 16 | 128 | 2.00 | 2.40 | 28.80 | 2.00 | 2.30 | 3.30 | 30 / 0 / 0 | 15/15 | 30/30 |
| 64 | 128 | 8.10 | 10.20 | 36.80 | 8.10 | 9.10 | 10.40 | 30 / 0 / 0 | 15/15 | 30/30 |
| 256 | 128 | 27.20 | 28.70 | 119.50 | 27.30 | 33.10 | 37.10 | 30 / 0 / 0 | 15/15 | 30/30 |
| 1 | 512 | 4.70 | 6.50 | 26.50 | 4.60 | 5.10 | 7.60 | 30 / 0 / 0 | 15/15 | 30/30 |
| 4 | 512 | 7.80 | 7.60 | 27.60 | 7.80 | 9.00 | 10.60 | 30 / 0 / 0 | 14/15 | 30/30 |
| 16 | 512 | 21.40 | 28.80 | 32.60 | 21.50 | 44.10 | 74.90 | 3 / 27 / 0 | 15/15 | 30/30 |
| 64 | 512 | 90.60 | 115.40 | 119.00 | 91.00 | 141.00 | 231.10 | 2 / 0 / 28 | 15/15 | 29/30 |
| 256 | 512 | 148.20 | 462.60 | 195.30 | 149.10 | 216.80 | 326.00 | 0 / 0 / 30 | 15/15 | 30/30 |
| 1 | 2048 | 22.50 | 158.90 | 29.90 | 22.50 | 45.20 | 95.90 | 0 / 30 / 0 | 14/15 | 30/30 |
| 4 | 2048 | 26.90 | 173.40 | 35.90 | 26.80 | 39.80 | 71.30 | 0 / 30 / 0 | 15/15 | 30/30 |
| 16 | 2048 | 91.20 | 847.80 | 120.00 | 90.50 | 142.60 | 240.10 | 0 / 1 / 29 | 15/15 | 30/30 |
| 64 | 2048 | 151.60 | 3,142.40 | 198.30 | 152.00 | 217.60 | 327.90 | 0 / 0 / 30 | 15/15 | 30/30 |
| 256 | 2048 | 402.20 | 12,026.40 | 419.30 | 400.20 | 498.90 | 654.10 | 0 / 30 / 0 | 15/15 | 30/30 |

Both individual misses were in run 5. For batch 1 at width 128, the selector chose the faster device but automatic latency exceeded the CPU measurement by 0.30 µs. For batch 64 at width 512, staged GPU execution took 14.20 µs longer than CPU. All 30 automatic trials passed for batch 256 at width 2048. Those trials include host transfers and use a different model preparation policy from the resident test.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 1 | 128 | CPU | 0.30 | 71.45 | 0.60 | 100.0% |
| 5 | 3 | 64 | 512 | staged | 114.90 | 123.55 | 129.10 | 12.4% |

### Other workloads

First CPU and first host show median first predictions, excluding model setup. Warm columns are medians unless marked. Event measures the resident stream. Queued is per-call time within 50-call groups. Rows per second uses mean resident wall time. The 4096 CPU product ran once per process for verification.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.80 | 66.70 | 0.02 | 27.50 | 12.90 | 7.10 | 6.49 | 38.20 | 77.50 | 157,894 |
| 17 × 127 × 131 | 6.45 | 113.45 | 4.00 | 28.10 | 15.70 | 10.75 | 7.95 | 43.80 | 75.90 | 750,101 |
| 1024 square | 11,556.30 | 880.95 | 9,276.60 | 645.80 | 54.10 | 49.38 | 45.25 | 76.70 | 225.50 | 17,173,104 |
| 4096 square | 841,942.15 | 11,272.50 | First only | 9,989.95 | 1,779.70 | 1,772.83 | 1,863.34 | 2,322.80 | 2,549.80 | 2,184,283 |
| Demo | 1.65 | 132.80 | 0.01 | 24.70 | 13.50 | 8.51 | 6.82 | 39.40 | 83.60 | 99,857 |
| Three layers | 11.05 | 73.50 | 7.30 | 29.40 | 17.60 | 12.61 | 9.93 | 50.00 | 90.80 | 621,598 |
| Residual | 5.80 | 43.70 | 2.70 | 31.00 | 12.00 | 6.56 | 1.72 | 38.60 | 68.20 | 849,267 |

### Other regressions

Against Queue, the first series flagged 1024 square resident p95 and batch 4 at width 128 host median. The confirmation flagged four batch 1 at width 128 metrics and both residual host metrics. No single metric repeated across both series against Queue. The table lists every metric flagged in either series, in µs. Prior 1–3 are Queue measurements. The comparison uses unrounded times and requires all three new values to be more than 5% above the prior median for a median flag or 10% above for a p95 flag.

| Workload | Mode | Metric | Prior 1 | Prior 2 | Prior 3 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 | resident | p95 | 36.70 | 35.30 | 37.40 | 37.40 | 37.70 | 50.80 | 58.20 | 53.00 | 58.20 |
| 1 × 128 | queued | p95 | 2.03 | 1.95 | 2.39 | 2.03 | 1.92 | 2.07 | 2.81 | 3.62 | 2.76 |
| 1 × 128 | host | median | 23.10 | 23.10 | 23.10 | 23.30 | 23.20 | 34.50 | 25.55 | 32.60 | 31.55 |
| 1 × 128 | host | p95 | 54.80 | 54.50 | 53.70 | 53.80 | 56.20 | 121.80 | 60.10 | 96.60 | 91.80 |
| 4 × 128 | host | median | 23.30 | 23.40 | 23.30 | 25.10 | 36.00 | 25.00 | 24.85 | 23.70 | 23.40 |
| 1024 square | resident | p95 | 55.20 | 56.20 | 56.20 | 86.40 | 74.10 | 82.90 | 77.10 | 55.30 | 76.10 |
| Residual | host | median | 25.60 | 37.15 | 24.30 | 24.30 | 24.40 | 24.30 | 33.70 | 37.10 | 36.50 |
| Residual | host | p95 | 60.00 | 129.00 | 55.00 | 57.70 | 56.90 | 55.50 | 95.70 | 113.50 | 124.30 |

Against Replay, the first series flagged only 1024 square resident p95. The confirmation flagged both residual host metrics, batch 1 at width 128 resident p95 and the targeted batch 256 at width 2048 resident p95. Only the last workload used the new configuration. Keep all flags visible until controlled measurements can separate system variability from changes in execution.

## Correctness and recovery

- Zig passed 75/75 CUDA-enabled and 36/36 CPU-only tests in both debug and fast modes. The baseline CPU target passed 36/36. Formatting and all 12 CUDA compilation steps passed. Python passed 70 tests each on Windows and Ubuntu 24.04 under WSL.
- The [new numerical test](../tests/optimization.zig) checks all 524,288 outputs against an FP64 reference using exactly representable inputs. It also exercises opt-out, a workspace budget one byte too small, missing optional symbols and a rejected configuration.
- Compute Sanitizer passed 39 device tests and a three-second stress run checking 68,330,400 values with zero reported errors or leaks.
- [Simulated loss](v1.0-resident-simulated.json) and [private CUDA context destruction](v1.0-resident-recovery.json) passed isolation, CPU fallback and fresh-process GPU restart checks.
- The [60-second stress run](v1.0-resident-smoke.jsonl) passed all six checkpoints and offline verification. It covered 473,768 CPU requests, 947,536 GPU requests and 14,248,572,600 checked values. Warmed process high-water growth was 270,336 bytes. The stress worker exercises general request handling. The numerical test and benchmarks cover split-K directly.

**Release decision.** Retain the measured tuning improvement in development. On a dedicated GPU, capture the submission calls and stream activity together, then repeat the same two fixed series with the existing thresholds. Investigate the other flagged cases before release. The [full-day test](V10.md#full-day-stress-test) covered an older build. Full-day validation, recovery checks on the final candidate and signing approval remain required.

## Recheck the measurements

Run these commands from the repository root. The first three checks reproduce the six independent passes, worker diagnostics and paired test. The last comparison exits 1 for the four confirmation flags against Replay. Substitute `p95q` for `replay` in the three reference filenames to compare against Queue. Use `resident1` through `resident3` in place of `resident-confirm1` through `resident-confirm3` to check the first series.

```sh
python -B benchmarks/check_streak.py --revision 749387e7d9470fbd0476f9d9f77a43fbafb2199b benchmarks/v1.0-resident1.json benchmarks/v1.0-resident2.json benchmarks/v1.0-resident3.json benchmarks/v1.0-resident-confirm1.json benchmarks/v1.0-resident-confirm2.json benchmarks/v1.0-resident-confirm3.json
python -B benchmarks/resident_tails.py benchmarks/v1.0-resident1.json benchmarks/v1.0-resident2.json benchmarks/v1.0-resident3.json --confirm benchmarks/v1.0-resident-confirm1.json benchmarks/v1.0-resident-confirm2.json benchmarks/v1.0-resident-confirm3.json
python -B benchmarks/replay_pairs.py --split-k benchmarks/v1.0-resident-pairs1.jsonl benchmarks/v1.0-resident-pairs2.jsonl benchmarks/v1.0-resident-pairs3.jsonl benchmarks/v1.0-resident-pairs4.jsonl benchmarks/v1.0-resident-pairs5.jsonl
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-replay1.json benchmarks/v1.0-replay2.json benchmarks/v1.0-replay3.json --after benchmarks/v1.0-resident-confirm1.json benchmarks/v1.0-resident-confirm2.json benchmarks/v1.0-resident-confirm3.json --enforce
```
