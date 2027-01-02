# Tracking 40 latency regressions

The [follow-up measurements](SEVEN.md) cover the seven outstanding GPU checks, a repeat of this build and two new candidates.

December 29–30, 2026 · [Measured source](https://github.com/AIndian/zig-ml-compiler/tree/a77ae1272524950bfceb163671c50ee228d600aa) · [Previous results](AUTO95.md) · [Qualification](../docs/QUALIFICATION.md#performance-qualification)

**Three consecutive 75/75 runs. Production remains on hold.** Under normal scheduling the final build passed all 225 dispatch trials, all 45 shape checks and all six GPU throughput checks. It cleared 35 of the 40 original repeated flags. Of those, 33 met their limits in every run. At 4 × 2048, automatic p95 passed twice and resident p95 passed once. Five original resident checks and two new checks exceeded their limits in every run.

## Results by build

Each row represents 520,000 timed predictions and 384,800,840 output values checked at block boundaries. All raw files are linked below. The 1024 and 4096 columns give resident throughput as a percentage of direct cuBLASLt throughput. Setup columns show the median across the 15 sweep shapes for calibration and all 22 workloads for replay setup. The release column uses the existing 70/75 minimum.

| Run and raw samples | Dispatch | Shapes | 1024 | 4096 | Calibration ms | Replay setup ms | Release checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AUTO95 1](v1.0-auto95-1.json) | 75/75 | 15/15 | 104.68% | 100.15% | 56.3954 | 0.0571 | Pass |
| [AUTO95 2](v1.0-auto95-2.json) | 75/75 | 15/15 | 103.20% | 100.19% | 56.5179 | 0.0581 | Pass |
| [AUTO95 3](v1.0-auto95-3.json) | 75/75 | 15/15 | 103.28% | 100.56% | 55.7964 | 0.0577 | Pass |
| [Control 1](v1.0-forty-control1.json) | 75/75 | 15/15 | 104.49% | 99.51% | 56.7274 | 0.0691 | Pass |
| [First 1](v1.0-forty-1.json) | 72/75 | 15/15 | 104.89% | 100.06% | 52.5536 | 0.6495 | Pass |
| [First 2](v1.0-forty-2.json) | 70/75 | 15/15 | 104.10% | 100.50% | 54.6634 | 0.7254 | Pass |
| [First 3](v1.0-forty-3.json) | 67/75 | 15/15 | 121.57% | 100.48% | 52.7659 | 0.6809 | Hold |
| [Events 1](v1.0-forty-event-1.json) | 75/75 | 15/15 | 102.17% | 98.69% | 54.6462 | 0.7575 | Pass |
| [Events 2](v1.0-forty-event-2.json) | 75/75 | 15/15 | 106.50% | 100.98% | 55.2731 | 0.8401 | Pass |
| [Events 3](v1.0-forty-event-3.json) | 74/75 | 15/15 | 104.15% | 98.79% | 54.7992 | 0.6976 | Pass |
| [Paired 1](v1.0-forty-paired-1.json) | 73/75 | 15/15 | 107.26% | 100.55% | 55.0823 | 0.7934 | Pass |
| [Paired 2](v1.0-forty-paired-2.json) | 69/75 | 15/15 | 105.82% | 100.95% | 55.7875 | 0.7611 | Hold |
| [Paired 3](v1.0-forty-paired-3.json) | 74/75 | 15/15 | 106.56% | 99.72% | 55.7921 | 0.8454 | Pass |
| [Final 1](v1.0-forty-wide-1.json) | 75/75 | 15/15 | 103.91% | 100.46% | 54.8087 | 0.6332 | Pass |
| [Final 2](v1.0-forty-wide-2.json) | 75/75 | 15/15 | 102.81% | 100.45% | 54.5738 | 0.6444 | Pass |
| [Final 3](v1.0-forty-wide-3.json) | 75/75 | 15/15 | 101.87% | 100.49% | 54.6134 | 0.6168 | Pass |

The first build left seven original flags and added 38. Events left 13 and added 32. Paired left 18 and added 35. The table separates remaining original flags from newly repeated ones. Its last column counts original measurements that met their limits in all three final runs.

| Mode | Original | First left | Events left | Paired left | Final left | Final new | All three within limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| host | 11 | 0 | 0 | 1 | 0 | 0 | 11 |
| queued | 14 | 0 | 3 | 7 | 0 | 0 | 14 |
| auto | 7 | 1 | 2 | 2 | 0 | 0 | 6 |
| resident | 7 | 6 | 7 | 7 | 5 | 1 | 1 |
| direct | 1 | 0 | 1 | 1 | 0 | 1 | 1 |

### Where the seven misses occur

The reference here is the original width-128 series. Wall time measures the entire call, event time covers the GPU stream between CUDA events, and gap is wall minus event for the **same sample**. The table takes each statistic after combining all 15,000 samples in the series. The worker range shows the smallest and largest final worker wall statistics. Times are in microseconds.

| Workload | Mode | Metric | Ref wall | Ref event | Ref gap | Final wall | Final event | Final gap | Worker range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | p95 | 57 | 51.68 | 5.304 | 65 | 56.192 | 6.876 | 60.2–77.2 |
| Residual | resident | median | 12 | 6.528 | 4.824 | 13 | 7.104 | 5.444 | 12.75–13.3 |
| Residual | resident | p95 | 34.7 | 28 | 24.676 | 40.5 | 32.672 | 20.592 | 35.1–42.9 |
| 16 × 128 | resident | p95 | 35 | 28.576 | 24.22 | 39 | 31.392 | 18.9 | 34.6–42.7 |
| 16 × 2048 | resident | p95 | 40.8 | 18.976 | 23.432 | 46.8 | 39.968 | 23.756 | 42.2–49.9 |
| 64 × 2048 | resident | p95 | 28.1 | 22.016 | 5.604 | 34.2 | 22.752 | 6.876 | 27.4–41.9 |
| 3 × 5 × 7 | resident | p95 | 36.8 | 30.56 | 23.776 | 41.2 | 33.376 | 24.352 | 38.2–43.9 |

- **Residual and 16 × 128.** The residual median increased inside and outside the event. At p95, the event span grew for both cases while the gap shrank. Optimizing the final host wait alone is unlikely to recover the difference.
- **16 × 2048.** Event p95 rose from 18.976 to 39.968 µs with little change in the p95 gap. The event span can include gaps between submissions and other activity on the GPU. It does not isolate the cost of multiplication.
- **64 × 2048.** Pooled wall p95 improved from 54.6 µs on AUTO95 to 34.2 µs, still over the 30.69 µs limit. The worker range spans both sides of the limit.
- **New flags.** The tiny resident workload missed by just 0.09 µs in its fastest run. Direct 1024-square p95 also rose. The direct control bypasses the compiler’s graph replay, so graph changes alone cannot explain every miss.

A separate [event experiment](v1.0-forty-events.csv) ran ten submission variants in rotating order, with 12 blocks per variant and size, 20 warmups and 1,000 measured calls per block. A local Zig probe used the same FP32 fixtures with the request dispatch exposed for instrumentation, checked the final output after each block and sorted the wall and event samples separately. CSV times are nanoseconds. Mid is sorted index 500, p95 index 949 and p99 index 989, counting from zero. The probe is diagnostic only.

| Median of block wall p95 in µs | Separate events | Driver calls | Captured start | Captured pair | Captured stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 128 | 41.40 | 41.10 | 39.75 | 39.70 | 40.65 |
| 4 × 2048 | 44.00 | 41.80 | 43.05 | 42.30 | 43.05 |
| 16 × 2048 | 46.00 | 45.75 | 45.95 | 45.80 | 45.95 |
| 64 × 2048 | 37.35 | 37.90 | 39.55 | 39.35 | 38.25 |

The columns correspond to `orig`, `driver`, `first`, `both` and `stop`. The CSV also covers driver calls with captured events, stream waits and a stream query. Capturing both events helped at 16 × 128 but still missed 38.06 µs. At 64 × 2048 it increased p95. The measured builds retain separate events on the wide resident path. These measurements came from a shared Windows desktop over two days. A controlled repeat on a dedicated host would help distinguish driver and system variation from changes in the kernels.

## How the comparison works

The [review script](review_latency.py) reconstructs the 40 flags from [AUTO95](AUTO95.md) against the three [width-128 confirmation runs](NARROW.md). For each workload and mode, the limits are the median of the three reference medians plus 5% and the median of the three reference p95 values plus 10%. A metric is flagged only when **all three** new runs exceed its limit. One run inside the limit clears the repeated flag. The table below also counts how many met the limit three times. A new miss means the metric was outside the original set of 40.

Each dispatch trial compares the median of 1,000 automatic calls to the faster measured median of CPU and explicit GPU with host transfers. The allowance is 10%. There are 15 shapes and five fresh processes per run. The existing qualification checks require at least 70/75 trials, 14/15 shape medians and 90% of direct cuBLASLt throughput at both large sizes. The stricter goal here requires 75/75 on **every** run and zero repeated regressions. All measurements use ordinary priority and the full 16-logical-processor mask on the same Ryzen 7 9800X3D and RTX 5090 desktop, Windows build 26300, driver 621.47 and Zig 0.17.1.

## What changed

The [control](v1.0-forty-control1.json) used the previous implementation at [389a44b](https://github.com/AIndian/zig-ml-compiler/tree/389a44b713b67dd915f3554d7e2e4dc3e19c2f68). It passed 75/75 while 35 of the original 40 measurements still exceeded their limits in that single run. That distinction matters because the dispatch score measures the gap to the current CPU or host GPU path. It says little about absolute GPU latency.

The [first build](https://github.com/AIndian/zig-ml-compiler/tree/5bcd04459b1244870ab6af646f26503880472e4b) changed three paths.

- **Queued execution** accounted for 14 flags. [Replay](../src/cuda/request.zig) can now capture eight complete FP32 plans for any supported model. Each timed group still runs 50 predictions on the device, with one immediate submission, six groups of eight and one last submission. All eight submissions and the wait count toward elapsed time.
- **Host transfers** accounted for 11 flags. The [copy kernel](../src/cuda/transfer.ptx) moves 32-bit words between pinned staging and ordinary GPU buffers. One graph handles the upload, model and download. Both CPU copies count toward wall time. The two smallest packed host cases keep mapped output. For the large square products the worker [registers existing pages](../src/cuda/registration.zig) once, pinning 8 MiB at 1024 and 128 MiB at 4096. Applications need stable, disjoint, whole-page buffers for that option.
- **Automatic selection** accounted for seven flags. [Calibration](../src/cuda/auto.zig) now considers mapped copy kernels starting at 8 KiB and raises the default per-runner pinned budget from 1 to 4 MiB. Users can disable the kernels or cap the budget. A CPU or direct selection releases the staging allocation. Faster explicit host calls also make the relative dispatch test harder to pass.

The [second build](https://github.com/AIndian/zig-ml-compiler/tree/4df9154b22a94997a5c3994760d6f7039cd3bf71) waits on a completion event for staged automatic calls. For six packed resident workloads, the graph itself records start and stop events. Each measured resident call still runs a single prediction and waits for completion. Ordinary resident calls accounted for seven original flags. One more involved the direct cuBLASLt control, which still bypasses replay. The second build also preserves ownership of any pages that CUDA fails to unregister and checks that a cached staged selection can reproduce the measured implementation.

The first host call remains uncaptured. The separate replay setup time includes graph creation, staging and registration. Automatic calibration includes its own allocations and timing trials. The [CUDA guide](../docs/CUDA.md#replaying-host-transfers) covers lifetimes, fallback behavior and opt-outs.

The [paired build](https://github.com/AIndian/zig-ml-compiler/tree/488246be72f0b442bec189f4cf155e94f9711a24) addresses the miss at 4 × 2048 in Events 3. Worker 3 measured staged and direct transfers at 46.5 and 66.5 µs initially. In confirmation those estimates became 46.6 and 29.4 µs. The selector cached direct transfers. Automatic execution took 30.55 µs against a measured host median of 27.70 µs, missing the 30.47 µs cutoff by 0.08 µs.

When both GPU paths contend and there is enough calibration time, the selector now interleaves three pairs of measurements within the same budget and uses the middle of three window medians for each transfer path. A [deterministic test](../tests/optimization.zig) makes only the last staged window slow. The earlier two windows preserve the faster choice.

For staged GPU calls the graph now records its own completion immediately after download when supported. The benchmark uses that path for the two smallest packed host transfers too. Packed queues now capture 24 calls per group, so a 50-call block submits one, 24, 24 and one. The [launch-count tests](../tests/dense128.zig) check the captured operations and replay count. Other models retain groups of eight to bound graph size. The single-call tests retain one completion wait per prediction.

The [wide build](https://github.com/AIndian/zig-ml-compiler/tree/a77ae1272524950bfceb163671c50ee228d600aa) addresses the 256 × 2048 miss in Paired 1. The explicit GPU path already tuned large products, while the automatic runner used the first supported algorithm. At this shape the automatic runner can now spend its existing 8 MiB workspace on four partial FP32 products if that wins the latency comparison. The explicit model still has 10 MiB. Tuning adds preparation time before calibration. On reuse the runner rebuilds descriptors for the current weights and checks compatibility and memory requirements before restoring the saved algorithm. The tests exercise new weights, a stale workspace and opt-out.

## CPU and automatic dispatch

These are pooled wall times in microseconds per prediction across the three final runs. The CPU column is the ordinary FP32 kernel. Automatic dispatch can also choose a prepared CPU kernel. CPU, host and automatic columns show medians unless marked. The three choice counts sum to 15 workers per shape.

| Batch × width | CPU | Host | AUTO95 auto | Auto | Auto p95 | Auto p99 | CPU / direct / staged | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 | 0.3 | 15.5 | 0.2 | 0.2 | 0.3 | 0.3 | 15 / 0 / 0 | 15/15 |
| 4 × 128 | 0.7 | 15.9 | 0.5 | 0.5 | 0.5 | 0.6 | 15 / 0 / 0 | 15/15 |
| 16 × 128 | 2.6 | 16.4 | 1.7 | 1.7 | 2.4 | 3.5 | 15 / 0 / 0 | 15/15 |
| 64 × 128 | 11.4 | 19.3 | 6.7 | 6.8 | 9.8 | 11.3 | 15 / 0 / 0 | 15/15 |
| 256 × 128 | 30.2 | 29.8 | 27.1 | 26.7 | 32.6 | 47.1 | 0 / 0 / 15 | 15/15 |
| 1 × 512 | 6.7 | 18.6 | 3.6 | 3.2 | 4.9 | 6.2 | 15 / 0 / 0 | 15/15 |
| 4 × 512 | 9.6 | 21 | 7 | 7.2 | 7.9 | 9.4 | 15 / 0 / 0 | 15/15 |
| 16 × 512 | 29.5 | 23 | 23.6 | 19.3 | 37.5 | 52.1 | 0 / 0 / 15 | 15/15 |
| 64 × 512 | 117.3 | 31.8 | 92.85 | 28.9 | 34.7 | 51 | 0 / 0 / 15 | 15/15 |
| 256 × 512 | 469.3 | 78.6 | 149.2 | 75.6 | 91.1 | 203.7 | 0 / 0 / 15 | 15/15 |
| 1 × 2048 | 158.9 | 22.5 | 22.5 | 19.5 | 38.6 | 52.8 | 0 / 0 / 15 | 15/15 |
| 4 × 2048 | 179.4 | 27.7 | 29 | 24.6 | 33.3 | 48.6 | 0 / 0 / 15 | 15/15 |
| 16 × 2048 | 851.6 | 37.8 | 96 | 35 | 41.2 | 54.7 | 0 / 0 / 15 | 15/15 |
| 64 × 2048 | 3,183.1 | 85.6 | 153.6 | 82.9 | 99.1 | 244.7 | 0 / 0 / 15 | 15/15 |
| 256 × 2048 | 12,239.4 | 282.9 | 403.3 | 284.4 | 333.9 | 530.3 | 0 / 0 / 15 | 15/15 |

At **256 × 2048**, 14 of 15 automatic runners selected four partial products using 8 MiB of workspace. One retained a 256-byte workspace. Median calibration cost for that shape grew from 614.0 ms on AUTO95 to 665.8 ms. Automatic p95 fell from 504.1 to **333.9 µs**, and p99 from 650.8 to **530.3 µs**. Across all shapes, 45 of 225 trials used paired transfer confirmation. The standalone CPU benchmark (`zig build bench -Doptimize=fast`) averaged 2,830 ns per 16 × 128 batch over 1,000 calls with checksum 228.2139.

The separate [automatic p95 check](auto_tails.py) passed 3/3 times at 1 × 512 but only 1/3 at 64 × 128. The latter measured 10.0, 10.0 and 7.7 µs against 9.68 µs. Comparing directly against AUTO95 instead of the older width-128 baseline flags automatic p95 at batches 16, 64 and 256 of width 128. Those are a separate comparison. Both [width-128 GPU limits](width_tails.py) passed 3/3. All 15 workers passed the [256 × 2048 resident limit](resident_tails.py) of 69.08 µs with pooled p95 of 51.8 µs and p99 of 91.3 µs.

## GPU timings

All times are pooled microseconds per call. Host includes both transfers. Resident keeps inputs and outputs on the GPU. Event p95 measures the corresponding resident GPU stream, while the wall percentiles include host submission and waiting. Their percentiles can come from different samples. Queued times divide a 50-call group by 50 and describe throughput.

| Workload | AUTO95 host p95 | Host p95 | AUTO95 resident p95 | Resident p95 | Event p95 | Resident p99 | AUTO95 queued p95 | Queued p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 59.7 | 40.9 | 40.3 | 41.2 | 33.376 | 62.9 | 10.336 | 2.894 |
| 17 × 127 × 131 | 58.4 | 47.4 | 42.3 | 41.7 | 35.52 | 66.6 | 12.332 | 6.332 |
| 1 × 128 | 43.5 | 41.4 | 36.8 | 36.9 | 29.856 | 54.9 | 2.232 | 1.694 |
| 4 × 128 | 49.1 | 41.6 | 49.3 | 37.8 | 30.56 | 58 | 2.506 | 1.852 |
| 16 × 128 | 58.3 | 41.3 | 39.3 | 39 | 31.392 | 60.4 | 2.236 | 1.974 |
| 64 × 128 | 60.4 | 42.7 | 41 | 41.9 | 35.264 | 67.2 | 3.11 | 2.606 |
| 256 × 128 | 182.1 | 43.5 | 41.9 | 41.6 | 33.76 | 59.9 | 3.458 | 3.318 |
| 1 × 512 | 90.8 | 45.7 | 50.1 | 42.9 | 35.808 | 69.7 | 13.084 | 4.962 |
| 4 × 512 | 57.8 | 48.8 | 42.7 | 42.6 | 35.968 | 65.7 | 12.224 | 6.054 |
| 16 × 512 | 77.3 | 46.8 | 42.3 | 42.5 | 36.096 | 67.9 | 11.012 | 5.442 |
| 64 × 512 | 183.6 | 44.4 | 42 | 41.5 | 35.424 | 63.4 | 11.34 | 6.442 |
| 256 × 512 | 266.2 | 99.9 | 44.7 | 45.8 | 36.992 | 66.4 | 14.52 | 10.816 |
| 1 × 2048 | 88.4 | 44 | 45 | 44.7 | 34.56 | 70.2 | 12.858 | 8.36 |
| 4 × 2048 | 72.7 | 41.7 | 44.9 | 44.1 | 24 | 65.6 | 17.806 | 11.444 |
| 16 × 2048 | 174.2 | 50.1 | 46.2 | 46.8 | 39.968 | 72.8 | 18.046 | 14.996 |
| 64 × 2048 | 285.5 | 107.4 | 54.6 | 34.2 | 22.752 | 63.6 | 21.564 | 19.766 |
| 256 × 2048 | 518.7 | 325.5 | 48.5 | 51.8 | 43.744 | 91.3 | 47.702 | 41.756 |
| 1024 square | 822.1 | 507.8 | 56.3 | 61.3 | 51.584 | 142.7 | 55.452 | 51.782 |
| 4096 square | 12,536 | 6,809.4 | 2,251.6 | 2,070 | 2,038.272 | 2,190.6 | 1,864.64 | 1,862.282 |
| Demo | 85.2 | 41.9 | 41.3 | 41.2 | 32.768 | 75.5 | 11.806 | 3.316 |
| Three layers | 86.9 | 45.6 | 45.2 | 45.5 | 36.832 | 76.7 | 13.084 | 7.286 |
| Residual | 57.9 | 41.6 | 39.9 | 40.5 | 32.672 | 64.2 | 2.494 | 1.84 |

## Individual regression checks

Each row is one of the original 40 checks or a new repeated flag. The limit comes from the width-128 reference. AUTO95 is the median of three run statistics. The next three values are individual final runs. A fraction counts runs at or below the limit. Open and New both mean zero of three passed. The comparison uses unrounded values. All times are in microseconds per prediction.

| Workload | Mode | Metric | Limit | AUTO95 | Run 1 | Run 2 | Run 3 | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 2048 | auto | median | 28.35 | 29 | 24.6 | 24.6 | 24.6 | 3/3 |
| 4 × 2048 | auto | p95 | 34.1 | 46.2 | 30.2 | 33.2 | 35.9 | 2/3 |
| 16 × 512 | auto | median | 22.575 | 23.7 | 19.3 | 19.5 | 18.9 | 3/3 |
| 16 × 2048 | auto | p95 | 130.46 | 141.3 | 44.3 | 40.4 | 40.7 | 3/3 |
| 64 × 2048 | auto | p95 | 196.68 | 219.4 | 99.6 | 98.7 | 99.1 | 3/3 |
| 256 × 512 | auto | p95 | 187.33 | 218.8 | 90.6 | 91.1 | 91.7 | 3/3 |
| 256 × 2048 | auto | p95 | 478.06 | 503.4 | 326.5 | 332.3 | 345.6 | 3/3 |
| 1024 square | direct | p95 | 62.7 | 74.3 | 63.7 | 65.7 | 65.4 | New |
| 4096 square | direct | p95 | 2,190.76 | 2,254.5 | 2,078.5 | 2,076.1 | 2,065.2 | 3/3 |
| 1024 square | host | p95 | 779.13 | 816.9 | 509 | 505.9 | 508.6 | 3/3 |
| 4096 square | host | p95 | 11,534.71 | 12,526.6 | 6,806.1 | 6,812 | 6,807.8 | 3/3 |
| 16 × 512 | host | median | 35.7 | 42.75 | 23 | 23.1 | 23 | 3/3 |
| 16 × 512 | host | p95 | 63.25 | 66.7 | 46.6 | 48 | 45.8 | 3/3 |
| 16 × 2048 | host | p95 | 162.91 | 173.9 | 50.2 | 51.4 | 46.3 | 3/3 |
| 64 × 128 | host | median | 38.325 | 40.2 | 19.3 | 19.5 | 19.3 | 3/3 |
| 64 × 512 | host | p95 | 164.12 | 177.2 | 45.7 | 43.7 | 43.9 | 3/3 |
| 64 × 2048 | host | p95 | 245.85 | 285.8 | 107.3 | 107.2 | 107.7 | 3/3 |
| 256 × 128 | host | p95 | 163.9 | 187.4 | 45.5 | 42.8 | 42.1 | 3/3 |
| 256 × 512 | host | p95 | 239.36 | 263.8 | 100.2 | 99.5 | 100.3 | 3/3 |
| 256 × 2048 | host | p95 | 498.63 | 506.8 | 325 | 324.3 | 327.2 | 3/3 |
| Demo | queued | p95 | 8.9232 | 10.946 | 3.302 | 3.24 | 3.334 | 3/3 |
| 1024 square | queued | p95 | 52.8 | 55.324 | 52.422 | 50.368 | 48.888 | 3/3 |
| 1 × 2048 | queued | median | 10.3719 | 10.445 | 7.926 | 7.902 | 7.858 | 3/3 |
| 4 × 512 | queued | p95 | 10.6458 | 11.732 | 10.372 | 6.05 | 5.648 | 3/3 |
| 4 × 2048 | queued | p95 | 15.0832 | 17.772 | 14.18 | 11.28 | 14.05 | 3/3 |
| 16 × 512 | queued | p95 | 9.9132 | 10.342 | 5.386 | 5.276 | 5.454 | 3/3 |
| 16 × 2048 | queued | p95 | 17.1138 | 17.768 | 14.32 | 16.282 | 12.316 | 3/3 |
| 64 × 512 | queued | p95 | 10.0958 | 10.798 | 8.526 | 6.924 | 5.822 | 3/3 |
| 256 × 512 | queued | p95 | 12.6346 | 14.774 | 11.628 | 10.86 | 8.21 | 3/3 |
| 256 × 2048 | queued | p95 | 45.353 | 48.24 | 41.548 | 41.252 | 42.118 | 3/3 |
| Three layers | queued | p95 | 11.9834 | 13.594 | 7.256 | 8.096 | 7.144 | 3/3 |
| 3 × 5 × 7 | queued | median | 6.5426 | 6.905 | 2.025 | 2.004 | 1.935 | 3/3 |
| 3 × 5 × 7 | queued | p95 | 7.986 | 9.728 | 2.53 | 2.674 | 3.062 | 3/3 |
| 17 × 127 × 131 | queued | p95 | 9.7262 | 11.914 | 6.14 | 6.108 | 6.42 | 3/3 |
| 4096 square | resident | p95 | 2,188.67 | 2,243.9 | 2,072.2 | 2,074.3 | 2,062.9 | 3/3 |
| Residual | resident | median | 12.495 | 13 | 13 | 13 | 13 | Open |
| Residual | resident | p95 | 37.95 | 39.9 | 41.1 | 40.3 | 39.5 | Open |
| 4 × 2048 | resident | p95 | 43.78 | 44.6 | 45.8 | 45.2 | 42 | 1/3 |
| 16 × 128 | resident | p95 | 38.06 | 38.8 | 38.4 | 40.5 | 38.2 | Open |
| 16 × 2048 | resident | p95 | 44.66 | 46.4 | 47 | 46.3 | 47.3 | Open |
| 64 × 2048 | resident | p95 | 30.69 | 42.6 | 32.6 | 31.6 | 38.8 | Open |
| 3 × 5 × 7 | resident | p95 | 40.81 | 40.2 | 40.9 | 41.2 | 41.4 | New |

## Individual dispatch misses

Each miss below exceeded 110% of the faster standalone median on that worker. All times are in microseconds. Paired and Events identify separate intermediate builds. Final identifies the wide build.

| Build | Run | Worker | Batch × width | Choice | CPU | Host | Auto | Above best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 1 | 4 | 16 × 512 | CPU | 29 | 24.2 | 28.5 | 17.8% |
| First | 1 | 4 | 256 × 512 | staged | 460.55 | 83.7 | 96.4 | 15.2% |
| First | 1 | 5 | 64 × 2048 | staged | 3,082.95 | 88.3 | 102.4 | 16.0% |
| First | 2 | 2 | 256 × 128 | staged | 40.5 | 31.7 | 47.3 | 49.2% |
| First | 2 | 2 | 16 × 2048 | staged | 862.55 | 40 | 55.3 | 38.3% |
| First | 2 | 3 | 64 × 2048 | staged | 3,126.6 | 92.7 | 103.2 | 11.3% |
| First | 2 | 4 | 16 × 2048 | staged | 854.5 | 40 | 56.2 | 40.5% |
| First | 2 | 5 | 4 × 2048 | staged | 177.1 | 28.8 | 44 | 52.8% |
| First | 3 | 1 | 256 × 512 | staged | 466.15 | 82 | 94.9 | 15.7% |
| First | 3 | 1 | 1 × 2048 | staged | 158.6 | 23.4 | 38.9 | 66.2% |
| First | 3 | 1 | 16 × 2048 | staged | 846.05 | 40 | 55.5 | 38.7% |
| First | 3 | 3 | 64 × 2048 | staged | 3,204.1 | 90.65 | 102.3 | 12.9% |
| First | 3 | 3 | 256 × 128 | staged | 28.5 | 32 | 46.7 | 63.9% |
| First | 3 | 3 | 16 × 512 | CPU | 28.9 | 23.3 | 26.5 | 13.7% |
| First | 3 | 4 | 16 × 2048 | staged | 936.7 | 40.7 | 56.3 | 38.3% |
| First | 3 | 5 | 64 × 2048 | staged | 3,158.3 | 88.5 | 103.4 | 16.8% |
| Events | 3 | 3 | 4 × 2048 | direct | 177.4 | 27.7 | 30.55 | 10.3% |
| Paired | 1 | 2 | 256 × 2048 | staged | 12,677.6 | 292.15 | 324.35 | 11.0% |
| Paired | 1 | 4 | 16 × 2048 | staged | 886.3 | 40.4 | 56.9 | 40.8% |
| Paired | 2 | 2 | 256 × 512 | staged | 475.3 | 83.3 | 97.2 | 16.7% |
| Paired | 2 | 2 | 1 × 2048 | staged | 161.4 | 23.6 | 40.9 | 73.3% |
| Paired | 2 | 4 | 16 × 512 | CPU | 29.1 | 23.1 | 27.7 | 19.9% |
| Paired | 2 | 4 | 256 × 512 | staged | 476.6 | 84 | 96.55 | 14.9% |
| Paired | 2 | 4 | 4 × 2048 | staged | 178.4 | 39.6 | 46.3 | 16.9% |
| Paired | 2 | 5 | 16 × 512 | CPU | 29.4 | 23.1 | 27.5 | 19.0% |
| Paired | 3 | 4 | 1 × 128 | CPU | 0.3 | 17.2 | 0.35 | 16.7% |

## Validation

The [60-second run](v1.0-forty-smoke.jsonl) passed all six checkpoints and offline verification, with 485,104 CPU requests, 970,208 GPU requests, 121,276 automatic CPU requests, zero fallbacks and zero outstanding tracked bytes at teardown. The separate three-second stress run under Compute Sanitizer found no errors or leaks. Both [simulated context loss](v1.0-forty-simulated.json) and [private CUDA context destruction](v1.0-forty-recovery.json) verified request isolation, CPU fallback and a successful CUDA restart. The [24-hour result](AUTO95.md#full-day-validation) belongs to the earlier build. This revision has only short endurance coverage.

### Tests and reproduction

Zig 0.17.1 passed 94/94 CUDA-enabled tests in both debug and fast mode, 39/39 CPU-only tests in both modes and 39/39 with the baseline CPU target. The compile-only CUDA check passed. Compute Sanitizer checked 55 GPU-specific tests with zero errors and zero leaked bytes. The 22-case smoke run passed. Python passed 117/117 tests on Windows and 117/117 on Ubuntu 24.04 under WSL2.

Use a checkout containing these evidence files to reproduce the review. The [review tool](review_latency.py) verifies SHA-256 checksums for all six historical references, checks the host and scheduling information and rejects duplicate trial blocks. The streak check verifies the expected candidate revision. Exit 1 on an enforced check means a performance miss. Exit 2 indicates invalid evidence.

```powershell
$files = 1..3 | ForEach-Object { "benchmarks/v1.0-forty-wide-$_.json" }
py -3.13 -B benchmarks/check_streak.py --revision a77ae1272524950bfceb163671c50ee228d600aa @files
py -3.13 -B benchmarks/review_latency.py @files --enforce
py -3.13 -B benchmarks/auto_tails.py @files --require-all
py -3.13 -B benchmarks/width_tails.py @files --require-all
py -3.13 -B benchmarks/resident_tails.py @files --require-below-limit
```

For fresh measurements, check out the [measured source](https://github.com/AIndian/zig-ml-compiler/tree/a77ae1272524950bfceb163671c50ee228d600aa) and follow [qualification](../docs/QUALIFICATION.md#performance-qualification). Run `python -B benchmarks/qualify.py fresh-1.json --processes 5 --release` three times with distinct output names. Keep all three runs, including any failed checks. Avoid concurrent stress tests or other benchmark jobs.
