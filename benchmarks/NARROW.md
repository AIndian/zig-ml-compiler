# Width-128 host and resident latency

The [next qualification report](AUTO95.md) checks the two automatic p95 regressions identified here and tracks the full-day validation.

December 27–28, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/0a754552c8eda623d07c3285078e4427e16a830c) · [Previous build](TAIL99.md) · [Qualification procedure](../docs/QUALIFICATION.md#performance-qualification)

**Both width-128 regressions cleared the roadmap check.** The last four runs met both original latency limits. Automatic dispatch passed five consecutive times under normal scheduling after an initial **69/75**. All 15 shape medians and both GPU throughput checks passed in every run. Production release remains on hold pending investigation of [two automatic dispatch regressions](#regression-review) and final release testing.

| Metric | Limit | Previous confirmation | New confirmation | Change |
| --- | ---: | ---: | ---: | ---: |
| 4 × 128 host median | ≤24.78 µs | 26.0 µs | **16.5 µs** | −36.5% |
| 256 × 128 resident p95 | ≤47.08 µs | 55.1 µs | **37.7 µs** | −31.6% |
| Automatic dispatch per run | ≥70/75 | 75, 75, 75 | **74, 73, 72** | −6 passes across 225 |

Each confirmation pools 15,000 single calls per GPU workload from the last three five-process runs. The limits use the [pre-regression confirmation](EVENTS.md), with no change to the [roadmap rules](../ROADMAP.md#measurement-and-release-criteria). Take the median of three host medians (23.6 µs) and add 5%. Take the median of three resident p95 values (42.8 µs) and add 10%. The pooled results in this report use all raw calls, so they can differ from the median of three run statistics.

### What changed

- **Small host calls** upload the input as before. An optional [mapped output](../docs/CUDA.md#mapped-output-for-small-host-calls) graph lets the GPU write the result into a pinned host allocation. After the final CUDA event completes, the CPU copies the result to the caller. This removes a separate device-to-host copy submission. The matrix uses this path at batches 1 and 4 with 512 and 2,048 pinned bytes respectively. Median replay setup at batch 4 increased from 37.8 to 255.6 µs. Ordinary host calls and the automatic selector retain their transfer APIs.
- **Resident calls** already have input and output on the GPU. [Preparation](../src/cuda.zig) now allows the [packed FP32 kernel](../src/cuda/dense128.ptx) through 256 rows for a single fused 128-wide product with bias and ReLU. Each row has its own thread blocks. The residual variant stays capped at 64 rows. The larger packed model also supports queued replay. The cuBLASLt path remains available through `.dense128 = false`. At batch 256, median model and request preparation rose from 381.5 to 537.9 µs. Explicit GPU allocation stayed at 656,384 bytes for the case including calibration.
- **Failure handling** in the [request](../src/cuda/request.zig) publishes a mapped graph or transfer binding only after instantiation succeeds. A fault-injection test caught the risk of retaining part of a failed binding. The tests now retry both setup paths, verify output on changing inputs and check that a failed completion cannot publish data.

The CPU, GPU and automatic paths still use FP32. Single GPU calls each record two events and wait once. Wall timing includes the upload and CPU copy for mapped host predictions. Event timing excludes the CPU copy. Before the first timed call in a block, the worker fills the caller output, device output and any mapped result with NaNs. Every block must reproduce the independent reference.

## Six consecutive runs

The machine ran Windows 11, Zig 0.17.1 in fast mode, a Ryzen 7 9800X3D and an RTX 5090 with driver 621.47. Every worker had normal priority and access to all 16 logical CPUs. No scheduling, power or clock settings were changed. GPU utilization snapshots before worker startup ranged from 0% to 35%. Those readings cannot establish load during an individual call.

The first three runs and the confirmation used the same build. Each run measured 22 workloads in five independent processes with 20 warmups and 1,000 calls per mode. The workers timed 3,120,000 calls and checked 2,308,805,040 output values at block boundaries. Peak working set was 962,068,480 bytes. Peak explicit GPU allocation was 201,347,072 bytes.

### Original latency limits

Times are µs per call. Host columns show batch 4. Resident columns show batch 256. “Over” counts individual wall times above the corresponding limit. The host target applies to the median and the resident target to the 95th percentile. A single run above its limit fails the optional strict check. Three consecutive violations in a series trigger the roadmap regression flag.

| Series or run | Host median | Host event median | Host p99 | Host over | Resident p95 | Resident event p95 | Resident p99 | Resident over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference 4–6 | 24.600 | 18.176 | 148.600 | 7,485 | 42.800 | 36.896 | 81.500 | 453 |
| Prior 1–3 | 36.200 | 23.344 | 209.100 | 8,739 | 53.900 | 38.240 | 102.900 | 1,120 |
| Prior 4–6 | 26.000 | 18.400 | 151.400 | 7,581 | 55.100 | 38.304 | 98.900 | 1,303 |
| Prior all | 32.900 | 18.816 | 181.100 | 16,320 | 54.600 | 38.304 | 101.100 | 2,423 |
| Run 1 | 25.250 | 11.648 | 125.500 | 2,517 | 59.900 | 35.616 | 117.300 | 672 |
| Run 2 | 22.000 | 11.200 | 111.200 | 2,407 | 54.200 | 33.664 | 66.500 | 325 |
| Run 3 | 16.300 | 10.544 | 50.600 | 1,736 | 38.600 | 31.488 | 46.200 | 46 |
| Run 4 | 16.800 | 11.072 | 53.800 | 1,732 | 38.000 | 29.600 | 47.800 | 55 |
| Run 5 | 16.300 | 10.624 | 49.700 | 1,744 | 37.900 | 30.336 | 46.100 | 46 |
| Run 6 | 16.600 | 11.008 | 52.800 | 1,795 | 37.300 | 30.016 | 46.000 | 44 |
| First three | 17.900 | 11.168 | 100.000 | 6,660 | 55.000 | 33.792 | 77.500 | 1,043 |
| Confirmation | 16.500 | 10.976 | 52.000 | 5,271 | 37.700 | 29.952 | 46.700 | 145 |
| All six | 16.800 | 11.104 | 83.400 | 11,931 | 42.600 | 32.544 | 63.100 | 1,188 |

The first run missed both limits. The second missed only resident p95. The strict six-run check therefore fails. **All 15 confirmation workers individually met both limits.** Across all 30 workers, 28 met the host target and 27 met the resident target, compared with 18 and 23 on the previous build.

Across the six runs, the host median fell from 32.9 to 16.8 µs. Resident p95 fell from 54.6 to 42.6 µs. Of the 1,188 resident calls above 47.08 µs, only 158 also exceeded that limit between CUDA events. The remaining delays need host and stream tracing. They cannot be attributed solely to the kernel.

### Paired comparisons

The [paired benchmark](../src/replay_pairs.zig) ran in two sessions, five processes per session. Each process alternated 20 pairs per case. Each block used 20 warmups and 1,000 singly timed calls. Both sides used the same FP32 inputs and replay. Neither side inserted sleeps. Host pairs used the same packed model, changing only the output path. The resident pair compared fused cuBLASLt to the packed kernel. Each session contributed 100,000 calls per side per case.

| Target and session | Previous µs | New µs | Faster pairs | Median paired change |
| --- | ---: | ---: | ---: | ---: |
| 4 × 128 host median, Dec 27 | 42.5 | 29.9 | 79/100 | −31.6% |
| 4 × 128 host median, Dec 28 | 25.3 | 16.5 | 100/100 | −32.4% |
| 4 × 128 host median, combined | 34.1 | 18.3 | 179/200 | −31.8% |
| 256 × 128 resident p95, Dec 27 | 64.7 | 62.1 | 79/100 | −10.1% |
| 256 × 128 resident p95, Dec 28 | 42.8 | 38.9 | 99/100 | −9.3% |
| 256 × 128 resident p95, combined | 58.8 | 58.5 | 178/200 | −9.4% |

The timing columns pool raw calls. Wins and median paired changes compare adjacent blocks. **Pooled paired resident p95 improved only 0.5%.** The corresponding pooled event p95 dropped from 39.488 to 34.720 µs. The first session had longer tails on both sides. The whole 31.6% confirmation improvement cannot be assigned to the kernel. The first session also missed both absolute limits, even with the new paths. These diagnostics are separate from the qualification series.

At 1 × 128 the combined host median dropped from 33.5 to 18.1 µs with 185 wins out of 200 pairs. Host p95 dropped from 107.4 to 64.4 µs. At 4 × 128 host p95 dropped from 109.1 to 66.1 µs. At 256 × 128 resident median fell from 18.0 to 14.4 µs and p99 from 111.7 to 99.6 µs.

Raw paired data for December 27 are in [process 1](v1.0-narrow-pairs1.jsonl), [process 2](v1.0-narrow-pairs2.jsonl), [process 3](v1.0-narrow-pairs3.jsonl), [process 4](v1.0-narrow-pairs4.jsonl), [process 5](v1.0-narrow-pairs5.jsonl). December 28 used [process 1](v1.0-narrow-repeat1.jsonl), [process 2](v1.0-narrow-repeat2.jsonl), [process 3](v1.0-narrow-repeat3.jsonl), [process 4](v1.0-narrow-repeat4.jsonl), [process 5](v1.0-narrow-repeat5.jsonl).

### Dispatch and throughput

A trial passes when the automatic median is within 10% of the faster eligible host path. A shape passes on the median of the five worker ratios. The GPU columns show median resident throughput as a percentage of direct tuned cuBLASLt throughput. Setup is median automatic calibration time in milliseconds. Each run needs at least 70 trials, 14 shapes and 90% on both GPU checks.

| Run and raw data | Trials | Shapes | GPU 1024 | GPU 4096 | Setup ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous 1](v1.0-tail991.json) | 73/75 | 15/15 | 102.21% | 100.28% | 56.50 | Pass |
| [Previous 2](v1.0-tail992.json) | 73/75 | 15/15 | 104.03% | 100.04% | 56.73 | Pass |
| [Previous 3](v1.0-tail993.json) | 73/75 | 15/15 | 103.08% | 100.21% | 56.54 | Pass |
| [Prior confirmation 4](v1.0-tail99-confirm1.json) | 75/75 | 15/15 | 102.87% | 100.45% | 56.25 | Pass |
| [Prior confirmation 5](v1.0-tail99-confirm2.json) | 75/75 | 15/15 | 102.02% | 100.22% | 56.11 | Pass |
| [Prior confirmation 6](v1.0-tail99-confirm3.json) | 75/75 | 15/15 | 102.18% | 100.41% | 56.29 | Pass |
| [Run 1](v1.0-narrow1.json) | 69/75 | 15/15 | 119.40% | 100.87% | 57.91 | Hold |
| [Run 2](v1.0-narrow2.json) | 74/75 | 15/15 | 102.94% | 100.22% | 55.65 | Pass |
| [Run 3](v1.0-narrow3.json) | 73/75 | 15/15 | 104.04% | 100.35% | 55.61 | Pass |
| [Confirmation 4](v1.0-narrow-confirm1.json) | 74/75 | 15/15 | 104.05% | 100.13% | 55.56 | Pass |
| [Confirmation 5](v1.0-narrow-confirm2.json) | 73/75 | 15/15 | 104.23% | 100.23% | 55.67 | Pass |
| [Confirmation 6](v1.0-narrow-confirm3.json) | 72/75 | 15/15 | 103.00% | 100.35% | 55.99 | Pass |

The previous six runs passed 444 of 450 trials. This build passed 435. The first run missed six trials. Runs 2–6 satisfied the requirement of at least three consecutive independent passes. All six runs are included.

<details>
<summary>All 15 dispatch misses, including the initial 69/75</summary>

Times are worker medians in µs. Excess is measured against the faster standalone median. In 14 of the 15 misses, automatic selection chose the faster device but the measured automatic call was slower. At 1 × 128, five misses were a 0.1 µs difference, one clock increment. Run 1, process 2 at 16 × 512 chose the GPU after a 23.5 µs direct calibration against 34.5 µs CPU. The later CPU measurement was faster. Every miss counts.

| Run | Process | Batch | Width | Selected | CPU | Host GPU | Auto | Excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 16 | 512 | direct | 28.70 | 92.70 | 65.90 | 129.6% |
| 1 | 3 | 1 | 128 | CPU | 0.30 | 17.60 | 0.40 | 33.3% |
| 1 | 4 | 1 | 128 | CPU | 0.30 | 37.70 | 0.40 | 33.3% |
| 1 | 4 | 16 | 512 | CPU | 28.40 | 33.70 | 36.60 | 28.9% |
| 1 | 5 | 4 | 512 | CPU | 7.60 | 93.80 | 9.60 | 26.3% |
| 1 | 5 | 4 | 2048 | direct | 172.80 | 38.80 | 65.70 | 69.3% |
| 2 | 4 | 4 | 512 | CPU | 7.50 | 29.50 | 9.30 | 24.0% |
| 3 | 2 | 4 | 512 | CPU | 8.90 | 29.20 | 10.40 | 16.9% |
| 3 | 3 | 64 | 128 | CPU | 8.30 | 37.65 | 9.80 | 18.1% |
| 4 | 2 | 256 | 128 | CPU | 28.70 | 117.15 | 32.15 | 12.0% |
| 5 | 4 | 1 | 128 | CPU | 0.30 | 16.70 | 0.40 | 33.3% |
| 5 | 5 | 1 | 128 | CPU | 0.30 | 18.20 | 0.40 | 33.3% |
| 6 | 1 | 4 | 128 | CPU | 0.70 | 18.10 | 0.80 | 14.3% |
| 6 | 2 | 64 | 128 | CPU | 10.00 | 39.25 | 11.80 | 18.0% |
| 6 | 5 | 1 | 128 | CPU | 0.30 | 18.00 | 0.40 | 33.3% |

</details>

## CPU and GPU benchmarks

The following tables use all 30 workers. Times are pooled µs per call unless marked. Queued samples divide the elapsed time for 50 calls by 50. At 256 × 128 the packed model now also supports queued replay, so queued gains combine a new kernel with fewer graph submissions.

<details>
<summary>Width-128 GPU results at all five batch sizes</summary>

| Batch | Mode | Prior median | New median | Prior p95 | New p95 | Prior p99 | New p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | host | 31.800 | 16.800 | 97.200 | 56.300 | 171.800 | 84.700 |
| 1 | resident | 11.500 | 12.300 | 43.300 | 41.700 | 78.400 | 60.900 |
| 1 | queued | 1.532 | 1.532 | 2.344 | 2.126 | 4.148 | 2.656 |
| 4 | host | 32.900 | 16.800 | 105.400 | 57.200 | 181.100 | 83.400 |
| 4 | resident | 11.900 | 12.100 | 52.300 | 44.000 | 89.900 | 61.000 |
| 4 | queued | 1.554 | 1.535 | 3.040 | 2.622 | 5.224 | 3.968 |
| 16 | host | 31.600 | 26.900 | 92.500 | 74.100 | 165.400 | 147.700 |
| 16 | resident | 11.900 | 12.400 | 40.500 | 46.000 | 70.200 | 65.300 |
| 16 | queued | 1.594 | 1.599 | 2.862 | 2.494 | 4.472 | 3.004 |
| 64 | host | 39.100 | 39.400 | 94.000 | 89.000 | 174.300 | 160.200 |
| 64 | resident | 13.500 | 14.000 | 42.400 | 41.500 | 79.800 | 60.000 |
| 64 | queued | 2.390 | 2.472 | 3.352 | 3.296 | 6.878 | 5.974 |
| 256 | host | 119.600 | 120.200 | 182.800 | 167.900 | 295.900 | 245.800 |
| 256 | resident | 17.500 | 14.100 | 54.600 | 42.600 | 101.100 | 63.100 |
| 256 | queued | 9.722 | 2.924 | 14.848 | 3.394 | 17.938 | 5.472 |

</details>

<details>
<summary>CPU, GPU with host transfers and automatic dispatch across the full sweep</summary>

Unmarked latency columns are medians. Device counts show CPU, GPU with direct transfers and GPU with staged transfers. The GPU host call here includes the final CPU copy for mapped results.

| Batch | Width | Previous auto | CPU | Host GPU | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Previous passes | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.30 | 0.30 | 16.80 | 0.30 | 0.40 | 0.40 | 30 / 0 / 0 | 30/30 | 25/30 |
| 4 | 128 | 0.60 | 0.70 | 16.80 | 0.60 | 0.70 | 0.80 | 30 / 0 / 0 | 27/30 | 29/30 |
| 16 | 128 | 2.00 | 2.40 | 26.90 | 2.00 | 2.50 | 3.30 | 30 / 0 / 0 | 30/30 | 30/30 |
| 64 | 128 | 8.00 | 10.10 | 39.40 | 8.00 | 11.30 | 12.70 | 30 / 0 / 0 | 30/30 | 28/30 |
| 256 | 128 | 27.50 | 28.60 | 120.20 | 27.20 | 36.50 | 40.70 | 30 / 0 / 0 | 30/30 | 29/30 |
| 1 | 512 | 4.60 | 6.60 | 28.40 | 4.70 | 7.20 | 7.90 | 30 / 0 / 0 | 30/30 | 30/30 |
| 4 | 512 | 7.80 | 7.60 | 29.50 | 7.70 | 10.70 | 13.00 | 30 / 0 / 0 | 29/30 | 27/30 |
| 16 | 512 | 21.70 | 28.80 | 38.60 | 22.50 | 47.40 | 87.00 | 4 / 26 / 0 | 29/30 | 28/30 |
| 64 | 512 | 90.70 | 115.00 | 119.10 | 93.40 | 135.80 | 187.10 | 3 / 0 / 27 | 30/30 | 30/30 |
| 256 | 512 | 148.60 | 462.00 | 193.10 | 147.70 | 186.10 | 267.70 | 0 / 0 / 30 | 30/30 | 30/30 |
| 1 | 2048 | 22.50 | 158.40 | 30.80 | 22.60 | 45.70 | 84.50 | 0 / 30 / 0 | 30/30 | 30/30 |
| 4 | 2048 | 27.00 | 174.60 | 38.50 | 27.30 | 61.80 | 97.50 | 0 / 30 / 0 | 29/30 | 29/30 |
| 16 | 2048 | 91.00 | 850.80 | 116.90 | 93.90 | 128.00 | 199.70 | 0 / 0 / 30 | 30/30 | 30/30 |
| 64 | 2048 | 153.70 | 3,152.70 | 195.40 | 150.70 | 187.10 | 270.00 | 0 / 0 / 30 | 30/30 | 30/30 |
| 256 | 2048 | 404.10 | 12,155.30 | 410.90 | 396.90 | 464.70 | 568.20 | 0 / 30 / 0 | 30/30 | 30/30 |

</details>

<details>
<summary>First predictions, throughput and resident latency for the other seven workloads</summary>

First CPU and first host are medians of first predictions after setup. Warm medians follow. Event covers the resident stream. Rows per second uses mean resident wall latency. The 4096 CPU case is checked once per process.

| Workload | First CPU | First host | CPU | Host GPU | Resident | Event | Queued | Resident p95 | Resident p99 | Resident rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.90 | 72.90 | 0.02 | 26.50 | 13.10 | 7.74 | 6.35 | 39.90 | 63.40 | 155,384 |
| 17 × 127 × 131 | 9.90 | 122.20 | 4.00 | 29.30 | 16.20 | 10.98 | 7.90 | 42.00 | 58.70 | 764,602 |
| 1024 square | 11,640.75 | 884.10 | 9,543.40 | 642.80 | 53.30 | 48.29 | 43.54 | 55.80 | 87.00 | 18,516,525 |
| 4096 square | 849,536.10 | 11,250.90 | First only | 9,700.70 | 1,741.70 | 1,731.62 | 1,776.72 | 1,995.90 | 2,056.00 | 2,287,716 |
| Demo | 1.60 | 128.70 | 0.01 | 25.70 | 13.90 | 8.54 | 6.71 | 40.30 | 62.90 | 100,287 |
| Three layers | 12.05 | 75.25 | 7.20 | 30.30 | 17.80 | 12.64 | 9.80 | 43.90 | 59.00 | 675,461 |
| Residual | 7.55 | 47.50 | 2.70 | 26.70 | 12.50 | 6.78 | 1.73 | 35.70 | 46.60 | 904,421 |

</details>

### Previous 256 × 2048 target

All six matrices passed the strict 69.08 µs resident p95 bound, but the individual worker check passed **29/30**, down from 30/30. Run 1, process 5 reached 76.0 µs with an event p95 of 45.760 µs. The confirmation passed 15/15 with a pooled p99 of 59.2 µs. All 30 workers used the same five-part FP32 product and 10 MiB workspace as the [earlier build](TAIL99.md).

Gap is wall minus event time for each call, in µs. Both over counts calls above 69.08 µs on both clocks. Longest counts consecutive wall misses within one process.

| Series or run | Wall median | Wall p95 | Wall p99 | Event p95 | Gap p95 | Wall over | Both over | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 1–3 | 46.000 | 48.100 | 146.300 | 42.688 | 5.496 | 271/15000 | 150 | 6 |
| Previous 4–6 | 45.900 | 47.300 | 159.000 | 42.240 | 5.260 | 229/15000 | 141 | 5 |
| Previous all | 45.900 | 48.000 | 151.700 | 42.400 | 5.364 | 500/30000 | 291 | 6 |
| Run 1 | 47.000 | 58.400 | 121.900 | 43.424 | 11.692 | 140/5000 | 43 | 7 |
| Run 2 | 46.000 | 48.000 | 61.600 | 42.784 | 5.500 | 35/5000 | 16 | 3 |
| Run 3 | 45.900 | 47.900 | 59.800 | 42.464 | 5.444 | 33/5000 | 21 | 3 |
| Run 4 | 46.000 | 48.000 | 59.900 | 42.624 | 5.528 | 34/5000 | 17 | 2 |
| Run 5 | 45.900 | 47.900 | 59.300 | 42.528 | 5.532 | 28/5000 | 16 | 1 |
| Run 6 | 45.900 | 47.200 | 57.500 | 42.208 | 5.212 | 27/5000 | 21 | 1 |
| First three | 46.600 | 48.600 | 82.100 | 42.848 | 5.756 | 208/15000 | 80 | 7 |
| Confirmation | 45.900 | 47.900 | 59.200 | 42.496 | 5.472 | 89/15000 | 54 | 2 |
| All six | 46.000 | 48.100 | 68.700 | 42.752 | 5.600 | 297/30000 | 134 | 7 |

### Regression review

The [comparison tool](compare_tails.py) flags a metric if all three runs exceed the previous confirmation median by more than 5% for median latency or 10% for p95. Against the previous confirmation it flagged five metrics in the first three runs. **Two automatic p95 regressions persisted through confirmation.** All 30 processes chose the CPU for both workloads.

- At **1 × 512**, the reference p95 was 4.8 µs. The median of three confirmation p95 values was 7.1 µs, up 47.9%. All 30 median-based dispatch trials passed.
- At **64 × 128**, the reference p95 was 8.8 µs. The confirmation median was 10.3 µs, up 17.0%. Two of 30 dispatch trials missed.

The table shows per-run wall times in µs. The first series also flagged the resident median at 4 × 128, automatic p95 at 4 × 512 and host median at 4 × 2048. None of these three persisted in confirmation. Against the earlier [event confirmation](EVENTS.md), the first series raised seven flags and the confirmation raised the same two automatic p95 flags. Neither reference flagged the requested host median or resident p95 in either series.

| Workload | Mode | Metric | Prior 4 | Prior 5 | Prior 6 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 128 | resident | median | 12.00 | 11.40 | 11.40 | 27.50 | 12.00 | 12.00 | 11.60 | 11.50 | 11.40 |
| 64 × 128 | auto | p95 | 8.80 | 8.70 | 8.90 | 11.70 | 10.50 | 10.70 | 10.30 | 10.00 | 12.40 |
| 1 × 512 | auto | p95 | 6.10 | 4.80 | 4.70 | 7.30 | 7.20 | 7.30 | 7.30 | 7.10 | 7.10 |
| 4 × 512 | auto | p95 | 7.80 | 8.50 | 9.70 | 12.40 | 10.60 | 10.60 | 8.60 | 9.90 | 9.40 |
| 4 × 2048 | host | median | 35.50 | 35.80 | 36.40 | 55.30 | 38.00 | 37.90 | 36.60 | 36.70 | 37.70 |

## Validation and release decision

- Zig passed 80/80 CUDA-enabled and 36/36 CPU-only tests in debug and fast builds. The baseline CPU passed 36/36. Formatting and all 12 CUDA compilation steps passed. The smoke benchmark completed all 22 workloads.
- [CUDA tests](../tests/dense128.zig) compare every element with an independent FP64 reference through batch 256. They cover batch 257 fallback, the original residual limit, pinning limits, missing mapping support, capture failure, retry, changed inputs, resident reuse and failed completion.
- The Python suite passed 97 tests each on Windows and Ubuntu 24.04 under WSL. [Width checks](../scripts/test_width_tails.py) cover equality, duplicate samples, a failing confirmation and release misses. The previous confirmation reproduces both original regressions.
- Compute Sanitizer reported zero errors and zero leaked bytes for 44 device tests and a three-second stress test that checked 64,962,000 values.
- [Simulated CUDA loss](v1.0-narrow-simulated.json) and [private context destruction](v1.0-narrow-recovery.json) passed isolation, CPU fallback and restart checks.
- The [60-second stress test](v1.0-narrow-smoke.jsonl) passed all six checkpoints and independent log verification. It completed 503,928 CPU and 1,007,856 GPU requests with 15,155,634,600 values checked. Warmed working-set growth was 274,432 bytes. This general stress workload exercises ordinary requests and replay. The new mapped output path is exercised by the device tests, paired comparison and full matrices.

**Keep production release on hold.** Investigate the automatic CPU tails and early GPU outliers on a dedicated system, including host submission and completion tracing. Repeat the full-day test and recovery checks on the final candidate. The [existing full-day run](V10.md#full-day-stress-test) predates these changes. Production signing approval is still required.

## Reproduce the checks

Follow the [qualification guide](../docs/QUALIFICATION.md#performance-qualification) for new collections. These commands read the committed measurements. The first reports all six runs. The next four check the fixed confirmation, the five consecutive passing runs, the previous worker target and the paired diagnostics. The last command intentionally returns 1 for the two automatic p95 regressions. Running `--require-all` across all six also returns 1 because of the first two runs.

```sh
python -B benchmarks/width_tails.py benchmarks/v1.0-narrow1.json benchmarks/v1.0-narrow2.json benchmarks/v1.0-narrow3.json --confirm benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json
python -B benchmarks/width_tails.py benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json --require-all
python -B benchmarks/check_streak.py --revision 0a754552c8eda623d07c3285078e4427e16a830c benchmarks/v1.0-narrow2.json benchmarks/v1.0-narrow3.json benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json
python -B benchmarks/resident_tails.py benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json --require-workers --max-pooled-p99-ns 247200
python -B benchmarks/replay_pairs.py --width128 benchmarks/v1.0-narrow-pairs1.jsonl benchmarks/v1.0-narrow-pairs2.jsonl benchmarks/v1.0-narrow-pairs3.jsonl benchmarks/v1.0-narrow-pairs4.jsonl benchmarks/v1.0-narrow-pairs5.jsonl benchmarks/v1.0-narrow-repeat1.jsonl benchmarks/v1.0-narrow-repeat2.jsonl benchmarks/v1.0-narrow-repeat3.jsonl benchmarks/v1.0-narrow-repeat4.jsonl benchmarks/v1.0-narrow-repeat5.jsonl
python -B benchmarks/compare_tails.py --before benchmarks/v1.0-tail99-confirm1.json benchmarks/v1.0-tail99-confirm2.json benchmarks/v1.0-tail99-confirm3.json --after benchmarks/v1.0-narrow-confirm1.json benchmarks/v1.0-narrow-confirm2.json benchmarks/v1.0-narrow-confirm3.json --enforce
```
