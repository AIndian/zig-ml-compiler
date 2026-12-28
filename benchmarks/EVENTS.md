# CUDA event submission and resident latency

December 26, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/6073238) · [Previous build](RESIDENT.md) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

**Follow-up** · [Worker p95 and pooled p99](TAIL99.md) evaluates a larger workspace and up to four consecutive helper submissions.

**All six runs met both targets under normal scheduling.** Batch 256 at width 2048 had a resident GPU p95 of **52.5–55.0 µs** in every five-process run. Each run passed at least 72 of 75 automatic dispatch trials. All 15 shape medians and both throughput checks passed every time.

The [stricter check](resident_tails.py) requires every run to have a wall p95 **below** 69.08 µs and pass the standard performance checks independently. Replaying the previous six matrices gave 2/6 below the limit. The same check passed 6/6 on this build.

| 256 × 2048 resident GPU | Previous six | New six |
| --- | ---: | ---: |
| Pooled median | 51.8 µs | 51.3 µs |
| Pooled p95 | 76.3 µs | 53.6 µs |
| Pooled p99 | 226.3 µs | 247.2 µs |
| Calls over 69.08 µs | 4,677 / 30,000 | 791 / 30,000 |
| Longest streak over limit in one process | 30 | 14 |
| Processes with p95 over limit | 8 / 30 | 4 / 30 |
| Automatic dispatch passes across all shapes | 448 / 450 | 447 / 450 |

Pooled p95 improved **29.8%**. Pooled p99 increased **9.2%**. Production release remains on hold while the longer delays, individual process variation and other workload regressions are investigated. The full-day test still covers an earlier revision.

## What changed

The [previous timing probe](RESIDENT.md#checking-submission-and-completion) found that changing how the caller waits did little for slow submissions. An additional [diagnostic trace](v1.0-events-location.jsonl) sampled the current logical processor immediately before each call. With the existing four-part FP32 product, median start-event submission was 24.4 µs on logical processor 0 and 2.7 µs elsewhere. Of the calls starting there, 17,922 of 21,103 exceeded 69.08 µs. Elsewhere, 999 of 54,897 did. This association on one shared desktop leaves the driver and OS cause unresolved.

The trace alternated 76 pairs of 1,000-call blocks with 20 warmups, rotating the order of four and five FP32 partitions. Each block followed a 25 ms or 1 ms pause according to the round. Both paths used the same two CUDA events and verified the result. Five partitions required 10 MiB of workspace and still had 88.7 µs pooled p95 versus 93.8 µs for four. The runtime retains the 8 MiB limit. Processor numbers appear only in this diagnostic trace.

The [new Zig runner](../src/cuda/resident.zig) uses the following rule.

1. The caller times the start-event submission. If two of the last eight local starts exceed 12 µs, it hands off the next start and graph launch to a sleeping helper. The threshold separates the two observed timing ranges.
2. The helper submits on the request’s existing CUDA context and stream. It signals the caller after enqueueing. No call is retried, skipped or combined with another.
3. The caller records the final event on the same stream and waits for completion. It resumes local submission with a fresh history. The wall timer includes the handoff, both event records, launch and wait.

The helper is an [opt-in Zig API](../docs/CUDA.md#adaptive-resident-submission). Each enabled runner creates one extra thread at setup. The OS controls placement and priority. The runtime reads no processor number. Median replay setup for this shape increased from 0.095 to 0.320 ms. The model, precision, graph, 8 MiB request workspace and 50,348,288 bytes of explicit GPU allocations for the case stayed the same. All 30 processes selected the same four-way configuration.

## Paired comparison

Five processes compared ordinary and adaptive submission on the same latency-tuned model, using separate requests. Each ran 20 pairs, alternating which path ran first. Half included 10 ms of idle time before each block’s warmups. Both orders appear equally often in each condition. The [worker](../src/replay_pairs.zig) warmed up 20 times, measured 1,000 complete calls per block and checked the output at each block boundary. Each side contributed 100,000 timed calls.

| Condition | Calls per path | Ordinary p95 µs | Adaptive p95 µs | Ordinary calls over | Adaptive calls over | Blocks missing target, ordinary / adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No added delay | 50,000 | 74.1 | 53.1 | 4,263 | 1,048 | 7 / 2 |
| 10 ms before warmups | 50,000 | 93.2 | 53.7 | 11,000 | 1,173 | 19 / 5 |
| Combined | 100,000 | 77.2 | 53.3 | 15,263 | 2,221 | 26 / 7 |

Pooled event p95 fell from 68.704 to 47.904 µs. Pooled wall median moved from 51.8 to 51.1 µs. Adaptive p95 won 52 of 100 individual pairs with a median paired change of −0.3%. Most of the gain came from fewer blocks with a burst of delays. The helper submitted 234 of 102,000 calls including warmups. The paired experiment is separate from qualification. The full matrices used their standard mode order with no added idle intervals.

Raw pairs are available for [process 1](v1.0-events-pairs1.jsonl), [2](v1.0-events-pairs2.jsonl), [3](v1.0-events-pairs3.jsonl), [4](v1.0-events-pairs4.jsonl) and [5](v1.0-events-pairs5.jsonl).

## Qualification results

Windows 11, Ryzen 7 9800X3D, GeForce RTX 5090, driver 621.47, Zig 0.17.1 fast build. The collector verified normal priority and access to all 16 logical CPUs for each worker. No changes were made to affinity, priority, clock or power settings. GPU utilization at worker start ranged from 1% to 75%. These snapshots do not measure utilization during individual calls.

The six consecutive runs used a fixed build and two series of three, with no dropped runs or trimmed samples. Each covered 22 workloads in five processes, 20 warmups and 1,000 measured calls per mode. Across the six runs, 3,120,000 calls were timed and 2,308,805,040 output elements checked at block boundaries. Peak process working set was 961,966,080 bytes. Peak explicit GPU allocation was 201,347,072 bytes.

The previous rows come from the [split-K build](RESIDENT.md). Trials count automatic medians within 10% of the faster host path. Shapes count passing median ratios across processes. The GPU columns show median resident throughput relative to direct tuned cuBLASLt, with a 90% minimum. Setup is median automatic calibration time in milliseconds. The result column covers the standard dispatch, shape and throughput checks.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Split-K 1](v1.0-resident1.json) | 75/75 | 15/15 | 102.67% | 100.37% | 56.26 | Pass |
| [Split-K 2](v1.0-resident2.json) | 75/75 | 15/15 | 105.12% | 100.31% | 56.11 | Pass |
| [Split-K 3](v1.0-resident3.json) | 75/75 | 15/15 | 102.52% | 100.46% | 56.32 | Pass |
| [Prior confirmation 4](v1.0-resident-confirm1.json) | 75/75 | 15/15 | 103.50% | 100.45% | 56.50 | Pass |
| [Prior confirmation 5](v1.0-resident-confirm2.json) | 73/75 | 15/15 | 102.19% | 100.23% | 55.92 | Pass |
| [Prior confirmation 6](v1.0-resident-confirm3.json) | 75/75 | 15/15 | 101.07% | 99.79% | 56.50 | Pass |
| [Adaptive 1](v1.0-events1.json) | 75/75 | 15/15 | 102.96% | 100.11% | 56.17 | Pass |
| [Adaptive 2](v1.0-events2.json) | 75/75 | 15/15 | 103.66% | 100.52% | 56.13 | Pass |
| [Adaptive 3](v1.0-events3.json) | 75/75 | 15/15 | 102.97% | 100.21% | 55.72 | Pass |
| [Confirmation 4](v1.0-events-confirm1.json) | 72/75 | 15/15 | 102.00% | 100.24% | 55.84 | Pass |
| [Confirmation 5](v1.0-events-confirm2.json) | 75/75 | 15/15 | 100.21% | 99.98% | 56.31 | Pass |
| [Confirmation 6](v1.0-events-confirm3.json) | 75/75 | 15/15 | 102.51% | 100.19% | 56.41 | Pass |

### Resident timing by run

Each run pools 5,000 measured calls for the target shape. The first three and confirmation summaries each pool 15,000. Latencies are in µs. Gap p95 uses per-call wall time minus event time. Wall over counts calls above 69.08 µs. Both over counts the subset that also exceeded it on the CUDA stream. Longest counts consecutive slow calls in one process.

| Series or run | Wall median | Wall p95 | Wall p99 | Event p95 | Gap p95 | Wall over | Both over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split-K 1–3 | 51.200 | 73.000 | 239.500 | 49.120 | 7.144 | 973/15000 | 341 | 23 |
| Split-K 4–6 | 51.900 | 93.200 | 207.500 | 69.440 | 28.012 | 3704/15000 | 865 | 30 |
| Split-K all | 51.800 | 76.300 | 226.300 | 68.416 | 27.332 | 4677/30000 | 1206 | 30 |
| Run 1 | 51.000 | 52.500 | 193.100 | 47.520 | 5.200 | 94/5000 | 56 | 10 |
| Run 2 | 51.800 | 53.800 | 196.100 | 48.128 | 5.492 | 140/5000 | 67 | 14 |
| Run 3 | 51.100 | 53.200 | 178.400 | 47.616 | 5.340 | 137/5000 | 66 | 10 |
| Run 4 | 51.100 | 53.200 | 272.900 | 47.776 | 5.304 | 120/5000 | 79 | 13 |
| Run 5 | 51.700 | 54.700 | 273.900 | 48.064 | 5.672 | 153/5000 | 92 | 6 |
| Run 6 | 51.700 | 55.000 | 220.600 | 48.320 | 5.856 | 147/5000 | 66 | 11 |
| First three | 51.200 | 53.200 | 193.800 | 47.872 | 5.356 | 371/15000 | 189 | 14 |
| Confirmation | 51.400 | 54.200 | 258.700 | 48.032 | 5.644 | 420/15000 | 237 | 13 |
| All six | 51.300 | 53.600 | 247.200 | 47.936 | 5.492 | 791/30000 | 426 | 14 |

The new runner handled 30,475 local and 125 helper submissions including warmups. Fourteen of the 30 processes used the helper. The following four processes individually exceeded the p95 limit. The other 26 were below it. Helper calls and slow starts include warmups. Timing columns and wall counts exclude warmups.

| Run.worker | Tuner index | Helper calls | Slow starts | Wall p95 | Event p95 | Gap p95 | Wall over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.3 | 3 | 23 | 58 | 74.400 | 48.736 | 23.136 | 76 | 14 |
| 3.1 | 3 | 27 | 70 | 77.700 | 51.616 | 25.688 | 92 | 10 |
| 5.1 | 3 | 8 | 33 | 89.400 | 53.280 | 7.592 | 67 | 5 |
| 6.3 | 3 | 17 | 44 | 73.300 | 48.160 | 10.112 | 66 | 11 |

All four used the same selected configuration. The full [per-process report](resident_tails.py) shows every wall and stream p95. A passing run establishes the five-process target on this host. It offers no guarantee for a particular process or individual request.

### CPU and GPU results

Times are in µs. The previous columns use all 30 processes from the split-K build. The CPU, host GPU and automatic columns show pooled medians for the new build. The three selection counts correspond to CPU, direct GPU transfers and staged GPU transfers. The automatic path includes host transfers. It uses its own calibration and keeps a single CPU inference thread.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 25.70 | 0.30 | 0.40 | 0.40 | 30 / 0 / 0 | 29/30 | 30/30 |
| 4 | 128 | 0.60 | 0.70 | 28.30 | 0.60 | 0.70 | 0.90 | 30 / 0 / 0 | 30/30 | 29/30 |
| 16 | 128 | 2.00 | 2.50 | 25.50 | 2.10 | 2.30 | 2.70 | 30 / 0 / 0 | 30/30 | 30/30 |
| 64 | 128 | 8.10 | 10.30 | 38.10 | 8.10 | 9.00 | 9.50 | 30 / 0 / 0 | 30/30 | 30/30 |
| 256 | 128 | 27.30 | 28.40 | 118.30 | 27.60 | 32.70 | 40.30 | 30 / 0 / 0 | 30/30 | 29/30 |
| 1 | 512 | 4.60 | 6.50 | 26.40 | 4.70 | 5.10 | 6.60 | 30 / 0 / 0 | 30/30 | 30/30 |
| 4 | 512 | 7.80 | 7.60 | 27.50 | 7.70 | 8.40 | 10.90 | 30 / 0 / 0 | 30/30 | 30/30 |
| 16 | 512 | 21.50 | 28.60 | 37.40 | 21.40 | 44.10 | 75.70 | 0 / 30 / 0 | 30/30 | 30/30 |
| 64 | 512 | 91.00 | 115.40 | 117.90 | 90.80 | 140.10 | 231.60 | 1 / 0 / 29 | 29/30 | 30/30 |
| 256 | 512 | 149.10 | 461.40 | 195.10 | 148.60 | 207.80 | 315.30 | 0 / 0 / 30 | 30/30 | 30/30 |
| 1 | 2048 | 22.50 | 158.70 | 30.20 | 22.50 | 45.00 | 102.80 | 0 / 30 / 0 | 30/30 | 30/30 |
| 4 | 2048 | 26.80 | 173.20 | 36.00 | 26.90 | 56.50 | 97.00 | 0 / 30 / 0 | 30/30 | 29/30 |
| 16 | 2048 | 90.50 | 840.70 | 120.20 | 90.70 | 138.50 | 242.10 | 0 / 1 / 29 | 30/30 | 30/30 |
| 64 | 2048 | 152.00 | 3,141.20 | 198.10 | 152.70 | 224.50 | 346.50 | 0 / 0 / 30 | 30/30 | 30/30 |
| 256 | 2048 | 400.20 | 12,066.00 | 418.70 | 399.90 | 507.20 | 662.50 | 0 / 30 / 0 | 30/30 | 30/30 |

All three dispatch misses occurred in run 4. The selector chose the faster standalone device in each case. Actual automatic latency was higher than the eligible host median by 24.30, 3.00 and 0.10 µs respectively. Each miss counts in the score. All 30 automatic trials passed for the 256 × 2048 target.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 4 | 2048 | direct | 172.80 | 35.50 | 59.80 | 68.5% |
| 4 | 3 | 256 | 128 | CPU | 28.30 | 120.70 | 31.30 | 10.6% |
| 4 | 5 | 4 | 128 | CPU | 0.60 | 23.20 | 0.70 | 16.7% |

First CPU and first host are medians of first predictions after setup. Other time columns are warm medians unless marked. Event covers the resident stream. Queued is time per call within 50-call groups. Rows per second uses mean resident wall time. The 4096 CPU case is checked once per process. The other product eligible for adaptive resident submission, 1024 square, improved from 76.7 to 56.1 µs pooled p95.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.70 | 78.35 | 0.02 | 26.60 | 13.00 | 7.20 | 6.48 | 36.70 | 60.20 | 161,121 |
| 17 × 127 × 131 | 7.80 | 103.50 | 4.00 | 27.20 | 15.60 | 10.69 | 7.86 | 42.10 | 69.50 | 763,562 |
| 1024 square | 11,658.25 | 849.45 | 9,315.20 | 646.60 | 54.10 | 49.34 | 45.25 | 56.10 | 199.10 | 17,919,940 |
| 4096 square | 837,045.10 | 11,231.20 | First only | 9,966.75 | 1,787.80 | 1,778.21 | 1,866.85 | 2,340.70 | 2,562.70 | 2,177,058 |
| Demo | 1.60 | 133.70 | 0.01 | 24.60 | 13.50 | 8.51 | 6.83 | 41.20 | 78.30 | 98,391 |
| Three layers | 12.20 | 74.40 | 7.30 | 29.00 | 17.60 | 12.61 | 9.86 | 44.60 | 76.70 | 664,652 |
| Residual | 6.10 | 48.85 | 2.80 | 25.20 | 11.80 | 6.56 | 1.72 | 36.50 | 60.60 | 873,692 |

### Regression review

The [comparison tool](compare_tails.py) reviews a metric when all three runs exceed the previous three-run median by more than 5% for a median or 10% for p95. The most recent three [split-K runs](RESIDENT.md) were the reference for both new series. The first series flagged three metrics. The confirmation flagged none. None of those three workloads use adaptive submission. The older [Replay reference](GPU_TAILS.md) flagged only the tiny host median in the first series and nothing in the confirmation. Values below are µs per call.

| Workload | Mode | Metric | Prior 4 | Prior 5 | Prior 6 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | host | median | 24.60 | 24.35 | 40.40 | 35.30 | 26.70 | 27.00 | 27.35 | 24.00 | 24.10 |
| 16 × 128 | queued | p95 | 2.16 | 2.19 | 2.23 | 4.56 | 3.37 | 2.97 | 2.13 | 2.39 | 2.69 |
| 16 × 512 | queued | p95 | 10.96 | 9.59 | 11.88 | 14.26 | 12.20 | 12.20 | 9.37 | 9.15 | 9.70 |

## Testing and release decision

- Zig passed 77/77 CUDA-enabled tests and 36/36 CPU-only tests in both debug and fast modes. Baseline CPU passed 36/36. Formatting and all 12 CUDA compilation steps passed.
- [Replay tests](../tests/replay.zig) inject delayed start events, check that exactly one call changes threads, verify each new input and count graph launches, event records and waits. They also exercise initialization failure and a failed launch without retry.
- Python passed 77 tests each on Windows and Ubuntu 24.04 under WSL. [Strict limit tests](../scripts/test_resident_tails.py) cover equality, a miss in the last confirmation, a failing dispatch score and malformed evidence.
- Compute Sanitizer passed 41 device tests and a three-second stress run checking 70,977,000 output values with zero reported errors or leaks.
- [Simulated loss](v1.0-events-simulated.json) and [private context destruction](v1.0-events-recovery.json) passed isolation, CPU fallback and CUDA restart checks.
- The [60-second stress run](v1.0-events-smoke.jsonl) passed six checkpoints and offline verification with 459,176 CPU requests, 918,352 GPU requests and 13,809,718,200 checked values. Warmed process high-water growth was 278,528 bytes. This general stress worker uses ordinary requests and replay. The paired and full measurements exercise the new helper directly.

**Keep the optimization available and production release on hold.** Repeat the timing study on a dedicated GPU with a synchronized host and GPU trace. Investigate the slower processes, the p99 increase and the three other flagged metrics. The [existing full-day run](V10.md#full-day-stress-test) predates these changes. Full-day validation and recovery on the final candidate and production signing approval remain open.

## Verify the evidence

Use the [qualification instructions](../docs/QUALIFICATION.md) for fresh runs. These commands read committed data. The first three verify the six independent runs and the paired comparison. The fourth compares the latest confirmation with the previous confirmation and returns zero. Replace the three `events-confirm` names with `events` to reproduce the first series and its three review flags, which return exit code 1.

```sh
python -B benchmarks/check_streak.py --revision 6073238cee917b61c4c6fc9a45425a605b3a8831 benchmarks/v1.0-events1.json benchmarks/v1.0-events2.json benchmarks/v1.0-events3.json benchmarks/v1.0-events-confirm1.json benchmarks/v1.0-events-confirm2.json benchmarks/v1.0-events-confirm3.json
python -B benchmarks/resident_tails.py benchmarks/v1.0-events1.json benchmarks/v1.0-events2.json benchmarks/v1.0-events3.json --confirm benchmarks/v1.0-events-confirm1.json benchmarks/v1.0-events-confirm2.json benchmarks/v1.0-events-confirm3.json --require-below-limit
python -B benchmarks/replay_pairs.py --submission benchmarks/v1.0-events-pairs1.jsonl benchmarks/v1.0-events-pairs2.jsonl benchmarks/v1.0-events-pairs3.jsonl benchmarks/v1.0-events-pairs4.jsonl benchmarks/v1.0-events-pairs5.jsonl
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-resident-confirm1.json benchmarks/v1.0-resident-confirm2.json benchmarks/v1.0-resident-confirm3.json --after benchmarks/v1.0-events-confirm1.json benchmarks/v1.0-events-confirm2.json benchmarks/v1.0-events-confirm3.json --enforce
```
