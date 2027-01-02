# January GPU confirmation

January 2, 2027 · [Measured checkout](https://github.com/AIndian/zig-ml-compiler/tree/66eb8a28113e7b5451ab29fc58a4211aa5c92ca8) · [December experiments](SEVEN.md) · [Performance qualification](../docs/QUALIFICATION.md#performance-qualification)

**All 225 dispatch trials passed under normal scheduling. Production remains on hold.** Three resident p95 checks missed all three times. The GPU and automatic dispatch scan found 13 additional repeated regressions. Of the seven targets, the residual median and tiny resident p95 met their limits in every run. Direct 1024-square p95 passed twice and residual p95 once.

The compiler, worker, collector and build files were unchanged from [6005c8c](https://github.com/AIndian/zig-ml-compiler/tree/6005c8c5c49ebf4ad2260038e71c1ed2cde7119b), which scored 74/75, 71/75 and 72/75 on December 30. The January results confirm a three-run streak on the same Ryzen 7 9800X3D and RTX 5090. The two series together show 442 passes in 450 trials. The difference between sessions cannot be attributed to a code change. Both series are retained in full.

## Dispatch and throughput

Each standard matrix used five fresh workers, normal priority and unrestricted CPU affinity. Each worker exercised 22 workloads with 20 warmups and 1,000 measured predictions per mode. A trial passes when the automatic median is within 10% of the faster standalone CPU or host GPU median. Throughput columns show resident throughput as a percentage of direct cuBLASLt at the indicated size. Both must reach 90%. All 45 shape checks and six throughput checks passed.

| Run and raw samples | Dispatch | Shapes | 1024 | 4096 | Calibration ms | Replay setup ms | Release checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Run 1](v1.0-seven-confirm-1.json) | 75/75 | 15/15 | 103.04% | 100.29% | 53.0032 | 0.7408 | Pass |
| [Run 2](v1.0-seven-confirm-2.json) | 75/75 | 15/15 | 99.85% | 103.12% | 53.3989 | 0.7494 | Pass |
| [Run 3](v1.0-seven-confirm-3.json) | 75/75 | 15/15 | 98.10% | 101.16% | 53.4392 | 0.7813 | Pass |

## Seven targets and additional regressions

The [verifier](review_seven.py) still uses the [original reference](NARROW.md) and the seven targets identified by [FORTY](FORTY.md). Limits are 5% above the reference median or 10% above the reference p95. Previous is the median of the three FORTY statistics. Run columns show January wall times in microseconds per prediction. For each run, the five workers are pooled before calculating the statistic. A single pass clears a repeated flag. Consistent performance requires three passes.

| Workload | Mode | Metric | Limit | Previous | Run 1 | Run 2 | Run 3 | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | p95 | 62.7 | 65.4 | 59.7 | 81.6 | 59.4 | 2/3 |
| Residual | resident | median | 12.495 | 13 | 11.5 | 11.4 | 11.4 | 3/3 |
| Residual | resident | p95 | 37.95 | 40.3 | 40.8 | 37.1 | 40.9 | 1/3 |
| 16 × 128 | resident | p95 | 38.06 | 38.4 | 42.2 | 39 | 42.9 | 0/3 |
| 16 × 2048 | resident | p95 | 44.66 | 47 | 47.8 | 48.9 | 47.7 | 0/3 |
| 64 × 2048 | resident | p95 | 30.69 | 32.6 | 43.4 | 43.5 | 46.9 | 0/3 |
| 3 × 5 × 7 | resident | p95 | 40.81 | 41.2 | 40.5 | 36.8 | 39.8 | 3/3 |
| 4 × 2048 | auto | p95 | 34.1 | 33.2 | 40.8 | 41 | 41 | New |
| 4096 square | direct | p95 | 2,190.76 | 2,076.1 | 2,266.9 | 2,419.5 | 2,394 | New |
| 1024 square | queued | p95 | 52.8 | 50.368 | 54.29 | 55.466 | 59.806 | New |
| 4096 square | queued | median | 1,863.7216 | 1,816.374 | 1,889.063 | 1,917.156 | 1,915.871 | New |
| 4096 square | queued | p95 | 2,010.0674 | 1,859.582 | 2,084.332 | 2,093.274 | 2,105.402 | New |
| 4 × 2048 | queued | p95 | 15.0832 | 14.05 | 17.56 | 15.548 | 19.998 | New |
| 256 × 512 | queued | p95 | 12.6346 | 10.86 | 13.84 | 13.434 | 13.202 | New |
| 4096 square | resident | p95 | 2,188.67 | 2,072.2 | 2,197.6 | 2,360.7 | 2,288.9 | New |
| 4 × 128 | resident | p95 | 37.84 | 37.6 | 42.9 | 38.7 | 42.5 | New |
| 4 × 2048 | resident | p95 | 43.78 | 45.2 | 45.2 | 44.9 | 45.9 | New |
| 256 × 128 | resident | p95 | 41.69 | 41.8 | 43.4 | 41.7 | 42.8 | New |
| 256 × 512 | resident | p95 | 46.86 | 45.8 | 47.9 | 47.7 | 51.4 | New |
| Three layers | resident | p95 | 47.08 | 45.3 | 47.9 | 48.1 | 49.4 | New |

The first seven rows show the requested checks. “New” marks metrics outside those seven that exceeded the original limits in all three January runs. Some also missed in December. The guarded December series had 28 repeated flags on this baseline and January had 16. Nine January flags were resident, five queued, one direct and one automatic.

Using the December guarded runs as the reference instead gives five repeated p95 increases. Four were automatic dispatch at 16 × 128, 64 × 128, 256 × 128 and 1 × 512. The fifth was queued GPU at 1 × 512. The [comparison tool](compare_tails.py) excludes standalone CPU latency.

All 15 workers passed the separate 256 × 2048 resident check. Run p95 values were 50.0, 52.5 and 50.3 µs against a 69.08 µs limit. Pooled p99 was 276.7 µs.

The [width-128 check](width_tails.py) uses an earlier reference. The 4 × 128 host median and 256 × 128 resident p95 passed three times against that reference. At 256 × 128 the earlier limit was 47.08 µs. The same p95 values missed the stricter 41.69 µs limit in the table above. The [automatic dispatch check](auto_tails.py) passed three times at 1 × 512 and twice at 64 × 128, where p95 was 10.6, 8.3 and 9.2 µs against 9.68 µs.

## Where the remaining time goes

This table pools each series before computing percentiles. December is the guarded build. The January event column measures time between the CUDA events. The wall statistic also includes submission and synchronization. Percentiles in different columns can come from different calls.

| Product | Mode | Metric | Limit | December | January | January event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 square | direct | p95 | 62.7 | 102.7 | 63.6 | 54.272 |
| Residual | resident | median | 12.495 | 12.2 | 11.4 | 6.176 |
| Residual | resident | p95 | 37.95 | 44.6 | 39.6 | 31.072 |
| 16 × 128 | resident | p95 | 38.06 | 45.3 | 41.6 | 32.768 |
| 16 × 2048 | resident | p95 | 44.66 | 55.4 | 48 | 37.056 |
| 64 × 2048 | resident | p95 | 30.69 | 42.6 | 44.5 | 23.84 |
| 3 × 5 × 7 | resident | p95 | 40.81 | 41.9 | 39.2 | 30.848 |

For each p95 target the diagnostic pairs wall and event times from **the same call** across 15,000 predictions. “Wall misses” counts individual calls above the p95 limit. “Event over” counts those misses whose event span exceeded the limit. “Gap over” counts misses where wall time minus event time exceeded 12 µs. The two counts can overlap. The gap can include driver work and waiting, so it does not identify a single cause. “Four apart” counts consecutive misses spaced exactly four calls apart within a worker. “Workers within” counts workers whose own p95 met the limit.

| Product | Wall misses | Event over | Gap over | Four apart / intervals | Workers within |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024 square direct | 776 | 559 | 339 | 11 / 761 | 11/15 |
| Residual | 878 | 350 | 290 | 232 / 863 | 5/15 |
| 16 × 128 | 1,015 | 448 | 287 | 334 / 1,000 | 4/15 |
| 16 × 2048 | 1,053 | 357 | 459 | 208 / 1,038 | 1/15 |
| 64 × 2048 | 1,170 | 391 | 711 | 94 / 1,155 | 0/15 |
| 3 × 5 × 7 | 627 | 255 | 227 | 144 / 612 | 12/15 |

At 64 × 2048, 711 of 1,170 wall misses had gaps above 12 µs. Only three starts were handed to the helper across the full series, including warmups. The five-in-eight trigger addresses sustained stalls and leaves many isolated delays untouched. At 16 × 128, one third of consecutive misses were exactly four calls apart. At 16 × 2048, the ten-part algorithm won in 13 of 15 explicit preparations and 13 automatic calibrations. Only one worker met the resident p95 limit. The current selection method measures event latency and grouped throughput, which leave part of the end-to-end delay unmeasured.

### Submission counters

Local includes calls tested against the trigger. Recovery counts calls handled by the adaptive policy after activation. The last column counts the subset submitted by the helper. These counters include all 20 warmups in each worker, for 15,300 calls per row.

| Case | Local | Over trigger | Activations | Recovery | Helper starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 14948 | 3613 | 6 | 352 | 18 |
| 1 × 128 | 14649 | 3529 | 11 | 651 | 48 |
| 4 × 128 | 14788 | 3617 | 8 | 512 | 13 |
| 16 × 128 | 14916 | 3589 | 6 | 384 | 22 |
| 64 × 128 | 14852 | 3535 | 7 | 448 | 18 |
| 256 × 128 | 14397 | 3170 | 15 | 903 | 37 |
| 16 × 2048 | 14788 | 2385 | 8 | 512 | 69 |
| 64 × 2048 | 15044 | 1063 | 4 | 256 | 3 |
| Residual | 14809 | 3607 | 8 | 491 | 27 |

## CPU and automatic performance

All latency values are microseconds per prediction. CPU and host are January medians. Automatic columns compare pooled medians, followed by January p95 and p99. Route counts reflect the 15 January workers.

The dispatch test compares against the faster backend in the same worker, so the perfect score can coexist with higher absolute latency. As a separate check, applying the same 5% median and 10% p95 allowances to standalone CPU timings against December flagged 14 of 42 statistics across 21 workloads. For example, the 4 × 2048 CPU median rose from a December reference of 176.8 µs to 203.15, 210.5 and 220.3 µs. These CPU observations are outside the seven-target gate.

| Batch × width | CPU | Host | December auto | January auto | Auto p95 | Auto p99 | CPU / direct / staged | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 | 0.3 | 14.3 | 0.2 | 0.2 | 0.3 | 0.4 | 15 / 0 / 0 | 15/15 |
| 4 × 128 | 0.8 | 15 | 0.5 | 0.5 | 0.8 | 0.8 | 15 / 0 / 0 | 15/15 |
| 16 × 128 | 3 | 15.7 | 1.7 | 1.7 | 2.4 | 3.4 | 15 / 0 / 0 | 15/15 |
| 64 × 128 | 11.5 | 19.5 | 6.7 | 6.9 | 9.9 | 10.9 | 15 / 0 / 0 | 15/15 |
| 256 × 128 | 31.9 | 29.7 | 27.3 | 24.5 | 41 | 175 | 0 / 0 / 15 | 15/15 |
| 1 × 512 | 6.9 | 19 | 3.4 | 3.4 | 4.4 | 4.6 | 15 / 0 / 0 | 15/15 |
| 4 × 512 | 9.9 | 20.1 | 7 | 7.2 | 8.9 | 13.2 | 15 / 0 / 0 | 15/15 |
| 16 × 512 | 30.2 | 21.5 | 17 | 16.3 | 34.1 | 53.2 | 0 / 0 / 15 | 15/15 |
| 64 × 512 | 118.4 | 31.7 | 26.7 | 26.8 | 38.6 | 173.1 | 0 / 0 / 15 | 15/15 |
| 256 × 512 | 475.3 | 78.2 | 72.7 | 72.9 | 90.1 | 351 | 0 / 0 / 15 | 15/15 |
| 1 × 2048 | 165.9 | 22.3 | 17.4 | 17.4 | 37.8 | 58.5 | 0 / 0 / 15 | 15/15 |
| 4 × 2048 | 214.2 | 27.4 | 22.5 | 22.5 | 40.9 | 59.4 | 0 / 0 / 15 | 15/15 |
| 16 × 2048 | 919.4 | 35.9 | 32.7 | 31 | 37.2 | 135.3 | 0 / 0 / 15 | 15/15 |
| 64 × 2048 | 3,268.65 | 86.2 | 82.3 | 80.6 | 96.9 | 359.4 | 0 / 0 / 15 | 15/15 |
| 256 × 2048 | 12,589.8 | 281.5 | 286.1 | 288.9 | 497.6 | 673.8 | 0 / 0 / 15 | 15/15 |

## GPU performance

Times are pooled p95 in microseconds per prediction unless marked p99. Host includes transfers. Resident waits once per inference on device inputs. Queued divides each group time by 50. Event is January resident CUDA event p95.

| Product | Dec host | Jan host | Dec resident | Jan resident | Jan event | Jan resident p99 | Dec queued | Jan queued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 80.4 | 43.6 | 41.9 | 39.2 | 30.848 | 102.7 | 3.128 | 2.208 |
| 17 × 127 × 131 | 77.8 | 50.4 | 84.9 | 44.9 | 38.56 | 102.3 | 9.39 | 8.784 |
| 1 × 128 | 80 | 43.3 | 40.5 | 40.2 | 31.712 | 91.5 | 1.762 | 1.704 |
| 4 × 128 | 56.4 | 44.5 | 42.1 | 41.4 | 33.44 | 99.1 | 2.024 | 1.706 |
| 16 × 128 | 83.2 | 45.9 | 45.3 | 41.6 | 32.768 | 98 | 2.376 | 1.714 |
| 64 × 128 | 71.7 | 58.3 | 63.3 | 44.6 | 36.608 | 107.4 | 3.584 | 2.55 |
| 256 × 128 | 81 | 53.3 | 46 | 42.6 | 34.4 | 111.4 | 3.706 | 3.148 |
| 1 × 512 | 69.4 | 50.8 | 78.7 | 57.1 | 39.328 | 169 | 6.672 | 8.206 |
| 4 × 512 | 57.6 | 51.8 | 64.6 | 50.9 | 40.896 | 201.1 | 9.214 | 10.808 |
| 16 × 512 | 64.5 | 51.1 | 84 | 45.9 | 38.848 | 132.7 | 7.952 | 8.27 |
| 64 × 512 | 81.6 | 50.9 | 62.9 | 46.5 | 39.968 | 118.9 | 9.706 | 9.206 |
| 256 × 512 | 132.6 | 105.4 | 52.2 | 48.9 | 40.768 | 136 | 11.754 | 13.472 |
| 1 × 2048 | 55.1 | 45.9 | 54 | 48.2 | 38.624 | 142.6 | 13.034 | 12.244 |
| 4 × 2048 | 66.6 | 47.8 | 64.8 | 45.3 | 24.8 | 106.4 | 16.85 | 17.564 |
| 16 × 2048 | 88.1 | 50.4 | 55.4 | 48 | 37.056 | 106 | 17.608 | 16.284 |
| 64 × 2048 | 141.3 | 109.2 | 42.6 | 44.5 | 23.84 | 104.3 | 21.608 | 24.386 |
| 256 × 2048 | 465.2 | 479.3 | 58.6 | 50.9 | 43.008 | 276.7 | 51.706 | 46.294 |
| 1024 square | 580.8 | 617.4 | 63.7 | 59.2 | 50.816 | 367 | 58.618 | 57.11 |
| 4096 square | 7,354.5 | 6,762.4 | 2,595.5 | 2,290.4 | 2,239.296 | 2,527.9 | 2,256.984 | 2,098.118 |
| Demo | 80.4 | 45.9 | 73.8 | 42.6 | 33.92 | 110.7 | 4.392 | 3.824 |
| Three layers | 77.7 | 48.3 | 75.5 | 48.5 | 39.936 | 113.8 | 10.828 | 10.832 |
| Residual | 80.3 | 44.6 | 44.6 | 39.6 | 31.072 | 100.5 | 1.8 | 1.914 |

### Pooled by mode

The workload mix affects these aggregate percentiles. The per-workload limits above determine the release decision.

| Mode | December p95 | January p95 | December p99 | January p99 |
| --- | ---: | ---: | ---: | ---: |
| cpu | 12,531.7 | 12,139.6 | 14,773.5 | 12,906.2 |
| host | 556.1 | 578.8 | 6,827.5 | 6,634.9 |
| queued | 56.276 | 55.082 | 1,966.398 | 2,011.012 |
| auto | 282.3 | 282 | 313.2 | 342.9 |
| resident | 222.1 | 280.1 | 2,028.4 | 2,058.6 |
| direct | 2,376.9 | 2,240.5 | 2,947.5 | 2,499.6 |

## Reproduction

The January series covered 1,560,000 timed predictions. The [validation record](SEVEN.md#validation) covers the same compiler code, including tests, the 60-second smoke run and both context recovery drills. After adding paired diagnostics, all 128 Python tests passed on both Windows and Ubuntu 24.04 under WSL2. The [GitHub jobs for the measured checkout](https://github.com/AIndian/zig-ml-compiler/actions/runs/53357518145) passed on Windows and Ubuntu. This revision has no new 24-hour result.

The following commands replay the saved data. Use the source SHA recorded by the collector. The strict seven-target check and automatic tail check return 1 on these data. A malformed or mismatched series returns 2. The diagnostic option prints paired counts without changing any gate.

```powershell
$files = 1..3 | ForEach-Object { "benchmarks/v1.0-seven-confirm-$_.json" }
$revision = "66eb8a28113e7b5451ab29fc58a4211aa5c92ca8"
py -3.13 -B benchmarks/check_streak.py @files --revision $revision
py -3.13 -B benchmarks/review_seven.py @files --revision $revision --diagnose --enforce
py -3.13 -B benchmarks/auto_tails.py @files --require-all
py -3.13 -B benchmarks/width_tails.py @files --require-all
py -3.13 -B benchmarks/resident_tails.py @files --require-below-limit
$december = 1..3 | ForEach-Object { "benchmarks/v1.0-seven-guard-$_.json" }
py -3.13 -B benchmarks/compare_tails.py --before @december --after @files
```
