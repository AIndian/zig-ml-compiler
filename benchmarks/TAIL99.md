# Resident GPU latency by worker and pooled p99

December 27, 2026 · [Measured Zig source](https://github.com/AIndian/zig-ml-compiler/tree/80ea8bd) · [Previous measurements](EVENTS.md) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

**Follow-up** · [Width-128 GPU latency](NARROW.md) checks the two confirmation regressions against the original limits.

**All 30 workers kept 256 × 2048 resident GPU p95 below 69.08 µs.** The slowest worker reached 68.3 µs, leaving 0.78 µs of margin. Across 30,000 calls, p95 fell 10.4% and p99 fell 38.6%. All six runs met the 70/75 dispatch requirement under normal scheduling. Two other workloads raised [regression flags](#regression-review) in the confirmation series. Production release remains on hold.

| 256 × 2048 resident GPU unless specified | Previous six runs | New six runs |
| --- | ---: | ---: |
| Workers below the p95 limit | 26/30 | **30/30** |
| Highest worker p95 | 89.4 µs | 68.3 µs |
| Pooled wall median | 51.3 µs | 45.9 µs |
| Pooled wall p95 | 53.6 µs | **48.0 µs** |
| Pooled wall p99 | 247.2 µs | **151.7 µs** |
| Calls above 69.08 µs | 791/30,000 | 500/30,000 |
| Calls above 247.2 µs | 300/30,000 | 204/30,000 |
| Longest streak above 69.08 µs | 14 | 6 |
| Automatic dispatch passes across all shapes | 447/450 | 444/450 |

A resident call runs inference with input and output already on the GPU. Wall time measures how long the caller waits. The p95 and p99 are the 95th and 99th percentiles of the raw calls. The [stricter verifier](resident_tails.py) checks each process independently, then pools all 30,000 samples for the p99 check. Both limits are exclusive. The previous data fail both tests. Every sample counts, including delays above the limits.

## Changes and cost

The [previous measurements](EVENTS.md) showed that moving one CUDA start event and launch to another thread could break up a series of long stalls. Four processes still had p95 values of 74.4, 77.7, 89.4 and 73.3 µs. Of the 300 calls above the old pooled p99, 290 also spent more than 200 µs between CUDA events. That interval can include gaps on the stream. Start-event submission alone could not explain the tail.

- The [Zig tuner](../src/cuda/tune.zig) now tries **five FP32 partial products** when the four-part configuration is available and the workspace allows it. At 256 × 2048 the extra partial result costs 2 MiB per concurrent request. The tuner checks cuBLASLt support for the exact dimensions, reads back the settings and checks the result against the first heuristic. It still considers at most four algorithms and compares three windows of 40 single products for each finalist. It keeps FP32 computation, bias and activation.
- The [resident runner](../src/cuda/resident.zig) can hand off **up to four consecutive submissions** after two of eight local start-event calls exceed 12 µs. A slow helper start ends the sequence early. The helper briefly polls for the next request during a sequence, checking elapsed time every 64 spin hints with limits of 100 µs and 10,240 hints. This costs host CPU time. Every inference has a separate launch, final event and completion wait. Wall latency includes the handoff.
- [Qualification](../docs/QUALIFICATION.md#performance-qualification) opts into a 10 MiB limit and `initBurst` on the two latency-tuned workloads. Only 256 × 2048 is eligible for the new partition count. The 1024 square uses the new submission policy. Applications keep the 8 MiB default budget and the original `init` behavior. See [CUDA options](../docs/CUDA.md#split-k-for-wide-products) and the [runner API](../docs/CUDA.md#adaptive-resident-submission).

## Paired comparison

Five fresh processes each ran 20 pairs on the same input. Each path had its own prepared FP32 model and CUDA Graph. Each block had 20 warmups, 1,000 individually timed calls and an output check. The order alternated, with a 10 ms pause before each side’s warmups in half of the pairs, balanced across both orders. The standard qualification runs had no added pauses. All five processes selected four partitions for the previous policy and five for the new one.

| Metric in µs | 8 MiB, single handoff | 10 MiB, up to four handoffs | Faster pairs | Median paired change |
| --- | ---: | ---: | ---: | ---: |
| Wall median | 51.1 | 46.0 | 100/100 | −10.0% |
| Wall p95 | 54.7 | 50.9 | 82/100 | −9.6% |
| Wall p99 | 277.7 | 275.4 | 48/100 | +0.3% |
| Event median | 46.208 | 41.152 | | |
| Event p95 | 48.032 | 42.784 | | |
| Event p99 | 268.064 | 266.464 | | |

The first two timing columns pool 100,000 calls per side. A win compares one block against its partner. Blocks missing the p95 goal fell from 11 to 8. Calls above 69.08 µs fell from 3,096 to 3,075. Including warmups, the helper submitted 351 of 102,000 calls on the previous path and 1,141 on the new one.

**The paired evidence is strong for median and p95, weak for p99.** The comparison changes both the workspace and submission policy together. Pooled p99 improved only 0.8% in this experiment and the typical pair moved slightly higher. The larger difference between qualification runs may include changes in system load. Neither experiment establishes a worst-case bound.

Raw pairs are available for [process 1](v1.0-tail99-pairs1.jsonl), [2](v1.0-tail99-pairs2.jsonl), [3](v1.0-tail99-pairs3.jsonl), [4](v1.0-tail99-pairs4.jsonl) and [5](v1.0-tail99-pairs5.jsonl).

## Qualification results

The reference machine ran Windows 11, Zig 0.17.1 in fast mode, a Ryzen 7 9800X3D and an RTX 5090 with driver 621.47. Every process reported normal Windows priority and access to all 16 logical CPUs. No affinity, clock, power or priority adjustments were used. GPU utilization snapshots before workers started ranged from 1% to 84%. These snapshots cannot identify what was running during a particular call.

The six consecutive runs used the same build in two series of three. Each run covered 22 workloads across five fresh processes with 20 warmups and 1,000 measured calls per mode. The workers timed 3,120,000 calls and checked 2,308,805,040 output values at block boundaries. Peak working set was 962,072,576 bytes. Peak explicit device allocation was 201,347,072 bytes.

A trial passes if the automatic median is within 10% of the faster standalone CPU or host GPU median. A shape passes the same check on the median ratio across five processes. The GPU columns give median throughput relative to direct tuned cuBLASLt, with a 90% minimum. Setup is median automatic calibration time. Each run must pass at least 70 trials, 14 shapes and both throughput checks. The first six rows reproduce the previous measurements.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Single 1](v1.0-events1.json) | 75/75 | 15/15 | 102.96% | 100.11% | 56.17 | Pass |
| [Single 2](v1.0-events2.json) | 75/75 | 15/15 | 103.66% | 100.52% | 56.13 | Pass |
| [Single 3](v1.0-events3.json) | 75/75 | 15/15 | 102.97% | 100.21% | 55.72 | Pass |
| [Prior confirmation 4](v1.0-events-confirm1.json) | 72/75 | 15/15 | 102.00% | 100.24% | 55.84 | Pass |
| [Prior confirmation 5](v1.0-events-confirm2.json) | 75/75 | 15/15 | 100.21% | 99.98% | 56.31 | Pass |
| [Prior confirmation 6](v1.0-events-confirm3.json) | 75/75 | 15/15 | 102.51% | 100.19% | 56.41 | Pass |
| [Burst 1](v1.0-tail991.json) | 73/75 | 15/15 | 102.21% | 100.28% | 56.50 | Pass |
| [Burst 2](v1.0-tail992.json) | 73/75 | 15/15 | 104.03% | 100.04% | 56.73 | Pass |
| [Burst 3](v1.0-tail993.json) | 73/75 | 15/15 | 103.08% | 100.21% | 56.54 | Pass |
| [Confirmation 4](v1.0-tail99-confirm1.json) | 75/75 | 15/15 | 102.87% | 100.45% | 56.25 | Pass |
| [Confirmation 5](v1.0-tail99-confirm2.json) | 75/75 | 15/15 | 102.02% | 100.22% | 56.11 | Pass |
| [Confirmation 6](v1.0-tail99-confirm3.json) | 75/75 | 15/15 | 102.18% | 100.41% | 56.29 | Pass |

### Resident latency at 256 × 2048

All 30 new processes chose five partitions. Explicit device allocations for this case rose from 50,348,288 to 52,445,440 bytes. Median preparation went from 22.73 to 20.37 ms and median replay setup from 0.320 to 0.321 ms. Including warmups, 17 workers used the helper for a total of 243 of 30,600 calls across 95 handoff decisions. The previous policy handed off 125 calls.

Times are in µs. Event measures the interval between the CUDA events. Gap is wall time minus event time for each call, computed before taking the percentile. Wall over and Both over count calls exceeding 69.08 µs on the wall clock and on both clocks respectively. Longest counts consecutive wall misses within one process.

| Series or run | Wall median | Wall p95 | Wall p99 | Event p95 | Gap p95 | Wall over | Both over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 1–3 | 51.200 | 53.200 | 193.800 | 47.872 | 5.356 | 371/15000 | 189 | 14 |
| Previous 4–6 | 51.400 | 54.200 | 258.700 | 48.032 | 5.644 | 420/15000 | 237 | 13 |
| Previous all | 51.300 | 53.600 | 247.200 | 47.936 | 5.492 | 791/30000 | 426 | 14 |
| Run 1 | 46.000 | 48.200 | 184.600 | 42.752 | 5.532 | 109/5000 | 55 | 6 |
| Run 2 | 46.000 | 48.200 | 93.200 | 42.720 | 5.548 | 76/5000 | 48 | 4 |
| Run 3 | 45.900 | 47.900 | 118.800 | 42.304 | 5.332 | 86/5000 | 47 | 3 |
| Run 4 | 45.900 | 47.300 | 215.000 | 42.272 | 5.236 | 66/5000 | 54 | 2 |
| Run 5 | 45.900 | 48.000 | 121.300 | 42.272 | 5.400 | 102/5000 | 43 | 5 |
| Run 6 | 45.900 | 47.100 | 119.400 | 42.176 | 5.200 | 61/5000 | 44 | 4 |
| First three | 46.000 | 48.100 | 146.300 | 42.688 | 5.496 | 271/15000 | 150 | 6 |
| Confirmation | 45.900 | 47.300 | 159.000 | 42.240 | 5.260 | 229/15000 | 141 | 5 |
| All six | 45.900 | 48.000 | 151.700 | 42.400 | 5.364 | 500/30000 | 291 | 6 |

Pooled CUDA event p99 fell from 240.992 to 65.696 µs. The distribution still has occasional long stalls. Of the 204 new calls exceeding 247.2 µs on the wall clock, 192 also exceeded 200 µs between events. Worker 5.3 had the highest wall p95 and the highest gap p95. Its event p95 was 43.296 µs.

<details>
<summary>All 30 workers, 1,000 timed calls each</summary>

Index is the zero-based winning candidate. Index 3 was the five-part product in every new process. Helper calls and slow starts include warmups. Slow starts count start-event calls taking more than 12 µs on either thread. The timing columns exclude warmups.

| Run.worker | Index | Helper calls | Slow starts | Wall p95 | Wall p99 | Event p95 | Gap p95 | Wall over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1 | 3 | 26 | 24 | 61.500 | 278.900 | 43.072 | 6.100 | 42 | 6 |
| 1.2 | 3 | 8 | 23 | 49.000 | 93.400 | 42.976 | 5.760 | 21 | 3 |
| 1.3 | 3 | 26 | 22 | 48.900 | 134.100 | 42.208 | 5.568 | 23 | 3 |
| 1.4 | 3 | 0 | 6 | 47.100 | 67.600 | 42.208 | 5.200 | 10 | 2 |
| 1.5 | 3 | 0 | 6 | 47.200 | 172.100 | 42.240 | 5.228 | 13 | 2 |
| 2.1 | 3 | 1 | 6 | 47.100 | 85.400 | 42.240 | 5.232 | 14 | 3 |
| 2.2 | 3 | 1 | 8 | 47.100 | 66.900 | 42.208 | 5.200 | 10 | 3 |
| 2.3 | 3 | 20 | 28 | 53.900 | 152.800 | 43.712 | 6.740 | 27 | 4 |
| 2.4 | 3 | 5 | 13 | 49.100 | 74.800 | 43.168 | 5.856 | 13 | 2 |
| 2.5 | 3 | 1 | 4 | 48.000 | 107.600 | 42.752 | 5.396 | 12 | 1 |
| 3.1 | 3 | 0 | 3 | 47.300 | 84.500 | 42.304 | 5.236 | 12 | 2 |
| 3.2 | 3 | 30 | 44 | 67.100 | 151.100 | 44.064 | 10.800 | 35 | 3 |
| 3.3 | 3 | 0 | 6 | 47.200 | 73.800 | 42.144 | 5.208 | 12 | 1 |
| 3.4 | 3 | 0 | 6 | 47.400 | 118.800 | 42.272 | 5.300 | 14 | 1 |
| 3.5 | 3 | 1 | 7 | 47.100 | 91.700 | 42.144 | 5.188 | 13 | 2 |
| 4.1 | 3 | 0 | 2 | 47.300 | 89.900 | 42.240 | 5.272 | 12 | 1 |
| 4.2 | 3 | 0 | 2 | 47.300 | 253.400 | 42.368 | 5.264 | 13 | 1 |
| 4.3 | 3 | 0 | 5 | 47.200 | 182.000 | 42.208 | 5.168 | 13 | 1 |
| 4.4 | 3 | 1 | 7 | 47.200 | 197.100 | 42.240 | 5.176 | 14 | 2 |
| 4.5 | 3 | 0 | 3 | 47.500 | 207.600 | 42.272 | 5.332 | 14 | 1 |
| 5.1 | 3 | 0 | 6 | 47.000 | 240.100 | 42.176 | 5.168 | 13 | 1 |
| 5.2 | 3 | 47 | 37 | 52.100 | 89.600 | 42.400 | 8.936 | 23 | 4 |
| 5.3 | 3 | 58 | 49 | 68.300 | 166.900 | 43.296 | 19.096 | 40 | 5 |
| 5.4 | 3 | 1 | 10 | 47.200 | 162.800 | 42.176 | 5.232 | 16 | 2 |
| 5.5 | 3 | 0 | 4 | 47.200 | 64.800 | 42.208 | 5.176 | 10 | 1 |
| 6.1 | 3 | 5 | 8 | 47.000 | 66.400 | 42.144 | 5.200 | 9 | 2 |
| 6.2 | 3 | 0 | 2 | 47.100 | 59.700 | 42.144 | 5.264 | 8 | 1 |
| 6.3 | 3 | 0 | 5 | 47.000 | 69.200 | 42.112 | 5.168 | 11 | 1 |
| 6.4 | 3 | 3 | 15 | 47.200 | 196.200 | 42.208 | 5.200 | 19 | 4 |
| 6.5 | 3 | 9 | 10 | 47.100 | 159.000 | 42.176 | 5.208 | 14 | 2 |

</details>

### CPU, host GPU and automatic dispatch

Times are pooled µs per call. Unmarked timings are medians. Host GPU includes transfers. The three device counts show how often automatic selection chose the CPU, a direct transfer or a staged transfer. Every 256 × 2048 dispatch trial passed.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 31.80 | 0.30 | 0.40 | 0.40 | 30 / 0 / 0 | 30/30 | 30/30 |
| 4 | 128 | 0.60 | 0.70 | 32.90 | 0.60 | 0.80 | 0.80 | 30 / 0 / 0 | 29/30 | 27/30 |
| 16 | 128 | 2.10 | 2.50 | 31.60 | 2.00 | 2.50 | 3.30 | 30 / 0 / 0 | 30/30 | 30/30 |
| 64 | 128 | 8.10 | 10.30 | 39.10 | 8.00 | 9.40 | 10.70 | 30 / 0 / 0 | 30/30 | 30/30 |
| 256 | 128 | 27.60 | 28.70 | 119.60 | 27.50 | 33.40 | 42.40 | 30 / 0 / 0 | 29/30 | 30/30 |
| 1 | 512 | 4.70 | 6.50 | 26.60 | 4.60 | 5.10 | 6.90 | 30 / 0 / 0 | 30/30 | 30/30 |
| 4 | 512 | 7.70 | 7.50 | 28.00 | 7.80 | 9.20 | 10.90 | 30 / 0 / 0 | 30/30 | 29/30 |
| 16 | 512 | 21.40 | 28.70 | 39.40 | 21.70 | 44.40 | 73.50 | 4 / 26 / 0 | 30/30 | 29/30 |
| 64 | 512 | 90.80 | 115.50 | 119.60 | 90.70 | 141.10 | 234.00 | 2 / 0 / 28 | 30/30 | 30/30 |
| 256 | 512 | 148.60 | 460.90 | 195.30 | 148.60 | 213.60 | 316.60 | 0 / 0 / 30 | 30/30 | 30/30 |
| 1 | 2048 | 22.50 | 158.30 | 30.30 | 22.50 | 43.90 | 73.70 | 0 / 30 / 0 | 30/30 | 30/30 |
| 4 | 2048 | 26.90 | 174.00 | 37.20 | 27.00 | 49.10 | 94.50 | 0 / 30 / 0 | 29/30 | 29/30 |
| 16 | 2048 | 90.70 | 852.60 | 120.00 | 91.00 | 146.60 | 257.10 | 0 / 0 / 30 | 30/30 | 30/30 |
| 64 | 2048 | 152.70 | 3,196.20 | 200.70 | 153.70 | 230.40 | 351.20 | 0 / 0 / 30 | 30/30 | 30/30 |
| 256 | 2048 | 399.90 | 12,450.25 | 415.80 | 404.10 | 513.20 | 657.50 | 0 / 30 / 0 | 30/30 | 30/30 |

All six dispatch misses are listed below. Excess is the percentage above the faster standalone median. At 4 × 128, a difference of 0.1 µs accounted for three misses. The scoring rule was unchanged.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 4 | 128 | CPU | 0.60 | 23.95 | 0.70 | 16.7% |
| 1 | 3 | 4 | 128 | CPU | 0.60 | 23.70 | 0.70 | 16.7% |
| 2 | 1 | 4 | 128 | CPU | 0.60 | 51.20 | 0.70 | 16.7% |
| 2 | 1 | 4 | 512 | CPU | 7.40 | 27.50 | 8.20 | 10.8% |
| 3 | 2 | 4 | 2048 | direct | 173.70 | 39.30 | 54.85 | 39.6% |
| 3 | 3 | 16 | 512 | CPU | 29.40 | 89.10 | 32.45 | 10.4% |

### Other workloads

First CPU and first host are medians of first predictions after setup. Other times are warm medians in µs unless marked. Queued is the cost per call in a group of 50 launches. Rows per second uses mean resident wall time. The 4096 CPU case runs once per process. On the 1024 square, which also uses the new helper policy, pooled resident p95 went from 56.1 to 56.8 µs and p99 from 199.1 to 231.0 µs.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.90 | 74.80 | 0.02 | 33.10 | 13.20 | 8.00 | 6.49 | 53.40 | 84.60 | 136,924 |
| 17 × 127 × 131 | 7.85 | 121.30 | 4.00 | 28.60 | 15.90 | 10.78 | 8.06 | 48.60 | 92.90 | 692,516 |
| 1024 square | 11,785.55 | 865.75 | 9,624.90 | 649.00 | 54.10 | 49.31 | 45.45 | 56.80 | 231.00 | 17,727,602 |
| 4096 square | 1,003,317.75 | 11,242.95 | First only | 10,102.85 | 1,786.00 | 1,776.32 | 1,862.90 | 2,331.70 | 2,564.20 | 2,175,495 |
| Demo | 1.60 | 130.45 | 0.01 | 26.25 | 13.50 | 8.48 | 6.98 | 41.80 | 81.50 | 97,288 |
| Three layers | 12.20 | 73.60 | 7.30 | 29.90 | 17.70 | 12.64 | 9.94 | 50.70 | 94.10 | 617,615 |
| Residual | 7.10 | 44.60 | 2.80 | 35.50 | 12.90 | 6.88 | 1.75 | 56.50 | 87.50 | 710,843 |

### Regression review

The [regression check](compare_tails.py) flags a metric if all three runs exceed the previous confirmation median by more than 5% for median latency or 10% for p95. **The first series flagged 12 metrics. The confirmation flagged two different metrics.** Neither series flagged 256 × 2048. Each comparison returned exit code 1, independently of the passing dispatch and throughput checks.

- **4 × 128 host median** rose from a reference of 23.6 µs to 29.55, 25.1 and 25.0 µs in the confirmation. The median of these three rose 6.4%.
- **256 × 128 resident p95** rose from 42.8 µs to 54.9, 54.1 and 57.0 µs. The median rose 28.3%. The pooled CUDA event p95 changed from 36.896 to 38.304 µs across those two three-run sets.

Neither workload uses the new helper or split-K search. Both need investigation on a dedicated GPU. Against the older [Replay reference](GPU_TAILS.md), the first series raised five flags and the confirmation raised one, the same 256 × 128 resident p95. The table shows all flags against the previous confirmation, in µs. The tiny workload is 3 × 5 × 7.

| Workload | Mode | Metric | Prior 4 | Prior 5 | Prior 6 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | host | median | 27.35 | 24.00 | 24.10 | 26.10 | 36.50 | 37.90 | 37.80 | 24.20 | 26.20 |
| 4 × 128 | resident | median | 11.40 | 11.30 | 11.90 | 12.00 | 12.20 | 13.10 | 12.00 | 11.40 | 11.40 |
| 4 × 128 | host | median | 23.60 | 23.30 | 33.05 | 23.80 | 39.90 | 40.20 | 29.55 | 25.10 | 25.00 |
| 4 × 128 | host | p95 | 53.60 | 54.20 | 112.00 | 66.50 | 138.50 | 152.20 | 89.10 | 54.00 | 89.80 |
| 4 × 128 | auto | median | 0.60 | 0.60 | 0.60 | 0.70 | 0.70 | 0.70 | 0.70 | 0.60 | 0.60 |
| 256 × 128 | resident | p95 | 42.50 | 43.00 | 42.80 | 44.40 | 53.00 | 59.30 | 54.90 | 54.10 | 57.00 |
| 4 × 512 | host | p95 | 55.40 | 55.30 | 73.50 | 67.30 | 62.70 | 102.10 | 56.50 | 87.50 | 96.70 |
| 16 × 512 | queued | median | 7.81 | 7.77 | 7.93 | 8.29 | 8.41 | 8.71 | 8.10 | 7.79 | 8.02 |
| 16 × 512 | queued | p95 | 9.37 | 9.15 | 9.70 | 13.92 | 12.53 | 10.67 | 9.48 | 10.00 | 11.99 |
| 64 × 512 | queued | p95 | 10.17 | 9.73 | 10.45 | 11.74 | 13.65 | 12.08 | 10.33 | 10.16 | 11.94 |
| 1024 square | direct | p95 | 56.50 | 57.10 | 90.30 | 81.60 | 79.70 | 97.80 | 95.60 | 57.10 | 58.10 |
| Three layers | queued | p95 | 13.49 | 11.52 | 13.23 | 14.80 | 14.62 | 15.59 | 14.13 | 12.33 | 13.16 |
| Residual | host | median | 24.30 | 24.10 | 24.60 | 37.00 | 38.45 | 30.75 | 37.40 | 24.70 | 38.30 |
| Residual | resident | median | 11.50 | 11.50 | 12.10 | 12.40 | 14.05 | 12.50 | 21.25 | 11.80 | 13.00 |

## Tests and release decision

- Zig passed 78/78 CUDA-enabled tests and 36/36 CPU-only tests in both debug and fast modes. The baseline CPU passed 36/36. Formatting and all 12 CUDA compilation steps passed.
- [GPU tests](../tests/optimization.zig) exercise the 10 MiB limit, one byte less and the original configuration, checking 524,288 outputs against an FP64 reference. [Replay tests](../tests/replay.zig) control the host clock while running real GPU work. They check the trigger boundary, four consecutive helper launches, early return, changed inputs and one completion per request.
- Python passed 88 tests each on Windows and Ubuntu 24.04 under WSL. After measurement, the verifier gained checks for prematurely shortened bursts and support for library padding within the workspace cap. The stricter checks were rerun on both revisions and the raw pairs. The measured Zig code was unchanged.
- Compute Sanitizer reported zero errors and zero leaked bytes across 42 GPU tests and a three-second stress run that checked 68,330,400 values.
- [Simulated loss](v1.0-tail99-simulated.json) and [destruction of a private context](v1.0-tail99-recovery.json) passed isolation, CPU fallback and GPU restart checks.
- The [60-second stress run](v1.0-tail99-smoke.jsonl) passed all six checkpoints and offline verification. It completed 439,984 CPU and 879,968 GPU requests, checked 13,232,518,800 values and recorded 282,624 bytes of warmed working-set growth. The general stress worker uses ordinary requests and replay. The paired tests and matrices exercise the new runner.

**Keep production release on hold.** Repeat the paired p99 comparison on a dedicated GPU with synchronized host and device tracing. Investigate the width-128 flags and the 1024-square p99 increase. Repeat the full-day test and recovery checks on the final candidate and obtain production signing approval. The [existing 24-hour test](V10.md#full-day-stress-test) covers an older build.

## Verify the evidence

Run the following commands from the repository root. The first three pass. The last two return exit code 1 with 12 and 2 flags respectively. The [qualification guide](../docs/QUALIFICATION.md#performance-qualification) covers new collections.

```sh
python -B benchmarks/check_streak.py --revision 80ea8bd7edb70a70ca5cc960decc952366fef646 benchmarks/v1.0-tail991.json benchmarks/v1.0-tail992.json benchmarks/v1.0-tail993.json benchmarks/v1.0-tail99-confirm1.json benchmarks/v1.0-tail99-confirm2.json benchmarks/v1.0-tail99-confirm3.json
python -B benchmarks/resident_tails.py benchmarks/v1.0-tail991.json benchmarks/v1.0-tail992.json benchmarks/v1.0-tail993.json --confirm benchmarks/v1.0-tail99-confirm1.json benchmarks/v1.0-tail99-confirm2.json benchmarks/v1.0-tail99-confirm3.json --require-workers --max-pooled-p99-ns 247200
python -B benchmarks/replay_pairs.py --tails benchmarks/v1.0-tail99-pairs1.jsonl benchmarks/v1.0-tail99-pairs2.jsonl benchmarks/v1.0-tail99-pairs3.jsonl benchmarks/v1.0-tail99-pairs4.jsonl benchmarks/v1.0-tail99-pairs5.jsonl
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-events-confirm1.json benchmarks/v1.0-events-confirm2.json benchmarks/v1.0-events-confirm3.json --after benchmarks/v1.0-tail991.json benchmarks/v1.0-tail992.json benchmarks/v1.0-tail993.json --enforce
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-events-confirm1.json benchmarks/v1.0-events-confirm2.json benchmarks/v1.0-events-confirm3.json --after benchmarks/v1.0-tail99-confirm1.json benchmarks/v1.0-tail99-confirm2.json benchmarks/v1.0-tail99-confirm3.json --enforce
```
