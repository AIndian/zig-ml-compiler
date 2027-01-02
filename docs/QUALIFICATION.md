# Qualifying a Zig ML build

A release candidate must pass correctness, memory, recovery, deployment and performance checks on each configuration it claims to support. The [January confirmation](../benchmarks/SEVEN_CONFIRM.md) tracks the outstanding GPU latency limits from the [December experiments](../benchmarks/SEVEN.md). The [latency review](../benchmarks/FORTY.md) follows the 40 regressions across four new builds. The [automatic dispatch report](../benchmarks/AUTO95.md) checks two CPU latency regressions. The [width-128 report](../benchmarks/NARROW.md) measures mapped host output and packed resident execution. The [previous report](../benchmarks/TAIL99.md) checks individual worker p95 and pooled p99. The [event submission report](../benchmarks/EVENTS.md) compares 256 × 2048 resident latency with the [split-K measurements](../benchmarks/RESIDENT.md). The [earlier matrix](../benchmarks/MATRIX.md) describes the diagnostic runs. The [first development report](../benchmarks/V10.md) covers the full-day run and the v0.5 and OxCaml comparisons. The [roadmap](../ROADMAP.md#measurement-and-release-criteria) defines the performance thresholds. Keep development packages separate from production releases.

## Tested configurations

Both environments used Zig 0.17.1, an AMD Ryzen 7 9800X3D and the **same** GeForce RTX 5090 (SM 12.0, 32,607 MiB, Windows driver 621.47). These tests cover x86-64 only.

| Host | CUDA driver / runtime API | cuBLASLt | Test scope |
| --- | --- | --- | --- |
| Windows 11 build 26300 | 13050 / 13050 | 130800 | CPU and CUDA tests, FP32 stress worker, recovery, packaged callers and timings |
| Ubuntu 24.04 under WSL2, glibc 2.39, kernel 6.18.58.1 | 13050 / 13040 | 130800 | CPU and CUDA tests, FP32 smoke and recovery, deployment, single-thread CPU comparisons |

Windows used the installed CUDA 13.4 toolkit's Compute Sanitizer. The API numbers above are values reported by the loaded libraries. The stress workload uses FP32 throughout. The existing [CUDA tests](CUDA.md) also exercise optional FP16 products. Other GPU families, native Linux GPU hosts and reduced-precision endurance are outside this evidence.

## Run a qualification check

Start in a clean checkout of the candidate revision. Use a fresh build, Python 3.13 on Windows or Python 3.12+ on Linux, and the [CUDA prerequisites](CUDA.md). Record the compiler version and target CPU. For a CPU-only install, omit the GPU steps and follow the [deployment checks](DEPLOY.md#check-the-installation).

```sh
zig fmt --check build.zig build.zig.zon src tests examples
zig build test --summary all
zig build test -Doptimize=fast --summary all
zig build test -Dcuda=true --summary all
zig build test -Dcuda=true -Doptimize=fast --summary all
python -B -m unittest discover -s scripts
zig build stress-bin recovery-bin -Dcuda=true -Doptimize=fast
python -B scripts/recovery.py recovery.json
python -B scripts/recovery.py recovery.json --summarize
python -B scripts/recovery.py context.json --destroy-context
python -B scripts/recovery.py context.json --summarize --destroy-context
python -B scripts/soak.py smoke.jsonl --seconds 60 --interval 10
python -B scripts/soak.py smoke.jsonl --verify
```

Use `py -3.13` or `python3` in place of `python` as appropriate. On Windows, also run `compute-sanitizer --tool memcheck --leak-check full --error-exitcode 77 ./zig-out/bin/stress.exe 3 1`. The arguments select three seconds of workload and one second between progress records. Run timed comparisons separately with the machine idle.

For the compact CPU candidate, first run the [performance qualification](#performance-qualification) below and pass the two automatic dispatch targets with `--require-all`. Run the endurance worker separately so it cannot compete with the latency tests.

For the full test reserve a continuous day on AC power. Give the file a new name for each attempt. Use `--worker PATH` if the binary is stored separately. Build from the recorded revision and retain the executable's SHA-256 with the log. A hash identifies a file but cannot prove how it was built.

```sh
python -B scripts/soak.py day.jsonl --require-day
python -B scripts/soak.py day.jsonl --verify --require-day
```

The supervisor refuses to overwrite a previous run. It records one JSON object per line and flushes each to disk. A pass requires a successful worker exit and 86,400 measured seconds after warmup. An interrupted file cannot be resumed or combined with other attempts. Review the final event, process exit and verifier result together.

## What runs for a day

The [Zig worker](../src/stress.zig) prepares eight explicit CPU/CUDA models and warms each with 20 groups of requests. Dimensions below give rows, reduction width and output columns. Each layer computes `ReLU(XW + b)`. Residual models then add the input back.

| Dimensions | Purpose |
| --- | --- |
| 3 × 5 × 7 | Tiny rectangular product |
| 17 × 127 × 131 | Odd vector tails and a different output width |
| 16 × 128 × 128 | Small residual block |
| 256 × 128 × 128 | Larger residual block |
| 64 × 512 × 512 | Wider product and larger weights |
| 1, 16 and 64 × 128 × 128 | Three fused dense models using the packed GPU kernel |

Each group submits two requests to different CUDA streams with separate page-locked output buffers. The first uses ordinary dispatch. The second replays a request-local graph prepared before warmup. A single host thread runs a third prediction on the CPU, then waits for both CUDA streams, alternating the wait order. The three requests use different inputs from a rotation of four. This tests multiple outstanding requests. It does not require simultaneous kernel execution or exercise concurrent host threads.

After each cycle of eight groups, the worker runs one automatic prediction at 1 × 512 and one at 64 × 128. Each runner calibrates CPU against direct CUDA with staging disabled, must select a prepared CPU panel and must match an independent integer calculation on all four rotating inputs. These two additional predictions test the selected CPU implementation over time. The performance matrices exercise the full selector including staging. The worker retains both panel allocations in the host memory tally and uses the supervisor’s below-normal priority on Windows.

The [supervisor](../scripts/soak.py) requires one verified replay per round on each shape at every checkpoint. New runs fail if replay cannot be initialized. Historical logs with two ordinary streams still verify and report zero replay requests. The worker also reports the kernel selected for each model. The new stress check requires the packed kernel for all three non-residual 128-wide models and the batch-16 residual. The larger residual must still use the general path. The `residual128_requests` total is part of `dense128_requests`. The verifier recognizes earlier eight-model runs without residual fusion and five-model runs without attributing packed kernel coverage to them.

Before each group, the worker fills output buffers with NaNs to catch partial writes. A separate integer calculation builds expected answers once. Inputs use multiples of 1/16, weights and biases use multiples of 1/64, and the dot products fit exactly in binary32. The worker checks **every element** on CPU and GPU. One mismatch fails the run. This workload complements the randomized, cancellation and ONNX validation tests.

## Reading the log

- `start` records the checkout, binary digest, operating system and thresholds. `ready` records the model set, GPU libraries, explicit backend selection, precision, warmed allocations and peak resident memory. No requests may switch backends in this test.
- `progress` records cumulative counts per shape. Each group adds one CPU call, two GPU calls and `3 × M × N` checked values. Time counters measure CPU inference, CUDA event spans and wall time until all three predictions complete. The stop events are recorded during the waits, so event spans include possible idle time during CPU work and the other stream's wait. Use the separate benchmark for isolated latency.
- The new `auto_cpu` metadata requires both `auto_cases` with their measured decisions. For each complete cycle, `auto_cpu_requests` increases by two and `auto_checked` by 8,704. The verifier recomputes these counts separately from the eight explicit models and accepts historical runs without crediting them with automatic coverage.
- The worker allows 128 MiB of tracked host storage and 128 MiB of explicit device allocations. Host storage includes requested heap payload and pinned buffers. Library internals, the stack and the CUDA context are outside that accounting. After warmup it rejects new pinned or device allocations and changes in live heap bytes at checkpoints.
- The [supervisor](../scripts/soak.py) checks the process high-water mark, the largest physical memory footprint reported by the OS. It uses peak working set on Windows and `VmHWM` on Linux. The ceiling is 1 GiB, with at most 64 MiB growth above the warmed peak. Neither metric measures total GPU memory usage.
- An eight-shape cycle taking over 30 seconds fails. The supervisor allows the interval plus 90 seconds for a worker message. The daily log needs 1,440 one-minute checkpoints, increasing counts and the same executable digest at exit. `complete` requires zero outstanding tracked bytes and zero fallbacks. A failed worker or watchdog termination blocks qualification.

## Performance qualification

Start with `zig build qualify -Dcuda=true -Doptimize=fast -- 0 --smoke` to check the device and all 22 cases. This short run uses two warmups and 50 calls per mode. The evidence collector rejects smoke data.

Use a clean checkout, an idle machine with `nvidia-smi` available and a fresh file for each run. Collect three standard matrices in sequence and verify them together. See the [dispatch report](../benchmarks/AUTO95.md) for the measured results.

```sh
python -B benchmarks/qualify.py matrix-1.json --processes 5
python -B benchmarks/qualify.py matrix-2.json --processes 5
python -B benchmarks/qualify.py matrix-3.json --processes 5
python -B benchmarks/check_streak.py --revision "$(git rev-parse HEAD)" matrix-1.json matrix-2.json matrix-3.json
python -B benchmarks/auto_tails.py matrix-1.json matrix-2.json matrix-3.json --require-all
```

The [automatic p95 check](../benchmarks/auto_tails.py) uses the 95th percentile of 5,000 wall times per shape per run. On the reference machine the limits are 5.28 µs for 1 × 512 and 9.68 µs for 64 × 128. They use the median p95 of the three [pre-regression confirmation runs](../benchmarks/TAIL99.md) plus 10%. `--require-all` requires each target in all three runs as well as all release performance checks. `--enforce` instead applies the roadmap’s three-consecutive-misses rule to each target. New matrices record both `cpu_compact` and panel bytes. The series must use a consistent layout for each shape.

The [collector](../benchmarks/qualify.py) verifies the complete workload and sample counts for each process. Every timing comes from [Zig](../src/qualify.zig). The matrix includes first calls, host and resident requests, queued throughput, automatic dispatch and a direct cuBLASLt control. The largest CPU product receives a single correctness and first-call check per process. The 4,096-square sustained measurements target GPU throughput.

Explicit GPU warm timings now use [request replay](CUDA.md#replaying-a-request). The first host prediction remains uncaptured. The worker records `replay_prepare_ns` separately and verifies each prediction block after enabling replay. The explicit host path still uses caller buffers. The direct cuBLASLt control still bypasses the graph. Capture costs, first requests and sustained latency should be compared separately.

The `dense128` field records the actual [packed kernel](CUDA.md#small-128-wide-dense-layers) choice in each row. It must agree with the automatic GPU candidate, and all workers and matrices in the series must agree on use of the kernel for eligible cases. The current sweep has five eligible batches at width 128. The `residual128` flag identifies packed execution on the 16 × 128 residual and must be false everywhere else. Historical data without the field remains readable.

With `width128` in the metadata, the packed dense kernel extends through batch 256. Older records keep the batch-64 ceiling. The `mapped_output_bytes` field counts pinned output bytes for the [mapped host path](CUDA.md#mapped-output-for-small-host-calls). In earlier matrices only packed width-128 batches 1 and 4 use it in the sweep, with 512 and 2,048 bytes respectively. It is zero elsewhere and throughout the new `captured_completion` matrices. Setup counts toward `replay_prepare_ns`. Each measured host call includes the upload, kernel, completion wait and CPU copy. The automatic selector still measures its own direct and staged routes.

With `timed_replay` in the metadata, all six packed workloads use [timed replay](CUDA.md#timing-one-resident-call) for single resident calls. Both event records are nodes in the graph. The host timer includes the graph launch and the completion wait. With `tiny` in the metadata, the 3 × 5 × 7 product also uses timed replay when the [tiny kernel](CUDA.md#tiny-fused-layers) is active. Its workspace must be zero. The checker verifies the actual dispatch across workers and matrices, including fallback when PTX compilation is unavailable.

With `queued_width = 8`, every FP32 model uses [queued replay](CUDA.md#queuing-repeated-resident-calls). All 50 API calls per queued sample still execute. At width eight, one immediate launch, six launches of eight full dispatches, and one final launch cover the group. There is still one event pair and one completion wait. Older `queued_replay` records without a width apply only to packed kernels. Single-call and automatic measurements stay separate. When `packed_queue_width = 24`, the six packed cases instead use one immediate submission, two groups of 24 and a final submission. The recorded width must match the actual kernel.

With `kernel_transfers` in the metadata, the first two transfer builds’ explicit warm host timings use the two tiny mapped-output cases described above, registered caller buffers for the large products, and [staged graph replay](CUDA.md#replaying-host-transfers) for the rest. The collector checks `registered_bytes` and `staged_bytes` against the combined FP32 input and output sizes. Registration and capture count toward replay setup. Uploads, downloads, staging copies, the event pair and the completion wait stay in the measured host call. Automatic calibration uses separate allocations with a 4 MiB limit. It evaluates copy kernels starting at 8 KiB. Historical matrices keep their original 1 MiB limit.

With `captured_completion`, every explicit warm host call up to 4 MiB uses staged replay with a graph completion event, including the two tiny packed cases. Larger transfers keep their registered buffers. The verifier checks the calibration budget and initial timing cutoff against `paired_transfers`. The [CUDA guide](CUDA.md) describes the three paired windows. With `stream_transfers`, the automatic candidate uses its private stream for completion when calibration uses mapped transfer kernels. The timing includes both host copies, launch and wait. Explicit host measurements still record both events.

The explicit GPU model uses `tune_latency` for products with 2²⁹ to fewer than 2³² multiply-adds in the large and sweep cases. This covers the 1,024 square and batch 256 at width 2,048. With `extended_tuning`, the explicit GPU path also tunes batches 16 and 64 at width 2048. For all latency cases, the verifier recomputes the 5% shortlist and selects the lowest median of three single-call CUDA event p95 values, breaking ties by grouped median and candidate order. The verifier checks each finalist’s three windows against the stored median and preserves compatibility with earlier one-window data. The direct control uses the same tuned algorithm as the resident request. The 4,096 square keeps the grouped median rule. With `auto_wide`, automatic calibration also tunes eligible single wide products under its own 8 MiB workspace limit. The original policy covers batch 256 at width 2048. The extended policy also covers 16 and 64 at that width. The verifier checks eligibility, the number of splits and the space required for the partial results. Earlier automatic runs used the default heuristic. Warm automatic latency is compared with the faster of CPU and the explicitly prepared GPU. Preparation is timed separately.

The `split_k_enabled` flag identifies the [additional search policy](CUDA.md#split-k-for-wide-products). The four- and five-part 128 × 128 tile search applies to 256 × 2048. With `tail_tuning` 256 × 2048 and 1024 square allow 10 MiB of workspace. The verifier checks the optional `split_k_index` for at least 8 MiB of FP32 partial outputs within the active limit, immediately followed by `split_k_five_index` for 10 MiB if offered. The last available 256 × 2048 split candidate must be in the final slot. Older runs keep their 8 MiB cap. A null index records fallback. An index matching the selection confirms actual use.

The extended policy records `extra_split_index` and `extra_split_parts` separately. At 16 × 2048 it may offer ten parts, at 64 × 2048 five, and at 1024 square two. The smaller batches keep the original 8 MiB workspace ceiling. Each proposed algorithm must reserve at least four bytes per output per partition. Unsupported configurations report a null index and zero parts. The selection and all measured trial times remain in the report.

With `adaptive_submission`, the [runner](CUDA.md#adaptive-resident-submission) handles only single resident calls for 256 × 2048 and 1024 square. The single CPU inference thread (`threads`) stays unchanged. `submission_threads` includes the caller and the extra waiting thread for these cases. Both use ordinary scheduling. The cost to create the helper is part of `replay_prepare_ns`. Its handoffs, clock reads and CUDA waits are inside wall timing. Each sample still executes one graph, two timing events and one completion wait. The direct control and queued, automatic and host paths keep their original dispatch.

With `guarded_submission`, the [resident runner](CUDA.md#adaptive-resident-submission) also handles packed layers, the tiny fused kernel and the two shorter latency-tuned wide products. Their `guard_ns` trigger is 26,500 for captured event pairs and 37,000 for the wide products. Five slow local calls in eight start a 64-call recovery interval. The verifier checks the counters against all 1,000 calls plus warmups, including a partial interval at block end. Each recovery call uses one separately recorded event pair, a single inference and a wait. `timed_replay` identifies the graph prepared for the local path. The trigger values do not change any acceptance limit.

Only adaptive rows have a non-null `submission` record. Its `local_calls` and `worker_calls` include warmups and must add up to 1,020 for a standard matrix. `slow_starts` counts start calls over 12 µs on either thread. `switches` counts decisions to hand off after two delayed local starts in eight. A handoff covers one launch for the original policy. With `tail_tuning` it covers up to four launches, stopping earlier if the helper also sees a slow start. A final decision may be pending when the block ends. Every completed sequence shorter than four must have a slow helper start in addition to the two local starts that triggered it.

The selector calibrates on separate inputs. For each shape and process, divide the automatic median by the lower of the CPU and host-to-host GPU medians. A ratio at or below 1.10 passes. The `--release` option requires all the following conditions.

- At least **70 of 75** individual trials must pass across five processes. With more processes the required fraction remains 14/15. At least 14 of the 15 shapes must pass by median ratio.
- Resident throughput must reach 90% of tuned direct cuBLASLt on each of the two large products.
- Every worker must use the standard timing protocol and normal scheduling. At launch the collector reads the worker’s CPU affinity and priority. Windows needs a process mask matching the system mask and the normal priority class. Linux needs access to all online logical CPUs, the default scheduling policy and nice value zero. A restricted CPU set or missing record prevents qualification. The collector never changes these settings.

The [repeatability check](../benchmarks/check_streak.py) applies `--release` to each supplied file. It requires at least three five-process runs with matching revision, OS, CPU, CUDA versions, GPU description, Zig build and scheduling. It rejects duplicate JSON keys and repeated sets of CPU, host and automatic samples, including reordered copies. A single failed run fails the entire check. The audit cannot detect omitted files, so retain all attempts and use the [GPU workflow](GPU_CI.md) to collect them together.

To require all 75 trials in each run, replay three new matrices with the [latency review](../benchmarks/review_latency.py). The command checks the recorded environment and the previous 40 flags against the same three width-128 reference runs. It separates remaining flags from new ones. With `--enforce`, a score below 75, a failed release check or any repeated flag returns 1. Invalid data returns 2.

```sh
python -B benchmarks/review_latency.py matrix-1.json matrix-2.json matrix-3.json --enforce
```

The [seven-check verifier](../benchmarks/review_seven.py) also pins the three [FORTY matrices](../benchmarks/FORTY.md) that identified five remaining and two additional regressions. It requires every one of those seven metrics to meet its original limit in all three runs. It rejects any new repeated flag and requires 75/75 in each run. Use the full measured source SHA for `--revision`.

```sh
python -B benchmarks/review_seven.py matrix-1.json matrix-2.json matrix-3.json --revision "$REVISION" --diagnose --enforce
```

For each p95 target, `--diagnose` pairs wall and CUDA event times for the same call. Among calls above the wall limit, it counts event spans above the same limit and gaps above 12 µs between wall time and event time. A call can count in both categories. The report also counts consecutive misses spaced four calls apart within a worker. These counts help investigate delays and have no effect on the pass criteria.

For a single diagnostic run, append `--release` to the collection command or run `python -B benchmarks/qualify.py matrix-1.json --summarize --release`. The collector saves complete measurements before returning nonzero on a miss. The standalone speed of the chosen backend helps diagnose selection errors. Only actual automatic latency counts. The historical `--enforce` option retains the earlier 90% individual threshold for replaying [older evidence](../benchmarks/MATRIX.md). Older records without scheduling data cannot satisfy `--release`.

### Comparing GPU latency

Keep three recorded matrices for each revision. Run the [comparison](../benchmarks/compare_tails.py) from a checkout containing the updated tools. Each series must use one commit and a matching environment. The tool replays the structural checks and reports the release pass count for each revision, including a failing baseline.

```sh
python -B benchmarks/compare_tails.py --before old-1.json old-2.json old-3.json --after matrix-1.json matrix-2.json matrix-3.json --enforce
```

For every GPU and automatic mode, the tool pools the five processes in each run, computes the median and 95th percentile (p95), and uses the median of three per-run statistics as the reference. All three new values must exceed the reference by more than 5% for the median or 10% for p95 to flag a regression. It also reports CUDA event times when available. A queued sample averages 50 calls. Its p95 describes those group averages.

The comparison also combines the raw samples from all 15 workers per revision, then computes pooled wall and event statistics and the percentage change in wall time. One worker contributes 1/15 of the observations, enough to move pooled p95. The repeated-regression rule still uses the three separate run values. Inspect both measures when deciding whether a fix is robust.

Use `--all` for the full comparison. With `--enforce`, exit code 1 indicates a repeated regression. Invalid evidence returns code 2. Passing this comparison and passing the [three-run release check](../benchmarks/check_streak.py) answer different questions. Investigate each flag before release.

To inspect the 256 × 2048 resident calls separately, use the [worker report](../benchmarks/resident_tails.py). It checks three standard matrices and reports wall p95, event p95 and the p95 of per-call wall time minus event time. The latter includes timer and synchronization overhead and can reflect scheduling delays. It cannot isolate one cause. The tool counts calls over 69.08 µs and consecutive slow calls within a worker. The original reference is 62.8 µs plus 10%. The diagnostic keeps all observations. With `--confirm` it verifies six distinct matrices from the same build and environment, reports each three-run decision separately and pools all six sets of calls. Use the full comparison for enforcement.

```sh
python -B benchmarks/resident_tails.py matrix-1.json matrix-2.json matrix-3.json
python -B benchmarks/resident_tails.py matrix-1.json matrix-2.json matrix-3.json --confirm matrix-4.json matrix-5.json matrix-6.json --require-below-limit
```

The optional `--require-below-limit` flag requires every matrix to pass the release performance checks **and** each matrix’s 256 × 2048 resident wall p95 to be strictly below 69.08 µs. Equality fails this stricter target. The historical regression rule still flags three consecutive values above the limit. The strict check returns 1 on a miss and 2 for invalid evidence. Use the absolute limit on the reference machine. Other hardware needs its own baseline.

For the stronger worker check, `--require-workers` includes that matrix check and requires every individual worker’s resident p95 to stay strictly below 69.08 µs. The optional `--max-pooled-p99-ns` takes an exclusive upper bound in nanoseconds. It calculates the 99th percentile from all supplied resident calls, keeping every outlier. The example uses the [previous pooled p99](../benchmarks/EVENTS.md) as the bound and includes 30 workers across both series.

```sh
python -B benchmarks/resident_tails.py matrix-1.json matrix-2.json matrix-3.json --confirm matrix-4.json matrix-5.json matrix-6.json --require-workers --max-pooled-p99-ns 247200
```

For the two width-128 regressions, [width_tails.py](../benchmarks/width_tails.py) uses the pre-regression [event confirmation](../benchmarks/EVENTS.md). The reference medians across three runs were 23.6 µs for the 4 × 128 host median and 42.8 µs for the 256 × 128 resident p95. The same 5% and 10% allowances as `compare_tails.py` give limits of **24.78 µs** and **47.08 µs**. Equality passes. These absolute numbers are specific to the reference system.

```sh
python -B benchmarks/width_tails.py matrix-1.json matrix-2.json matrix-3.json --confirm matrix-4.json matrix-5.json matrix-6.json --enforce
```

Each statistic pools five workers within a matrix. `--enforce` requires the release checks in every matrix and rejects a target above its limit in all three runs of either series. Replace it with `--require-all` to require both limits in every matrix. Omitting both flags prints the results without enforcing thresholds. A performance miss returns 1 when enforced. Malformed evidence returns 2.

### Paired dispatch checks

Use the [paired worker](../src/replay_pairs.zig) to check whether a difference persists when the paths alternate within one process. It measures the same prepared FP32 model with two requests, using the same host buffers and exact reference answers as the matrix. Each of six cases runs 20 pairs. Ordinary dispatch goes first in ten pairs and replay goes first in ten. Each block includes 20 single warmups, then 1,000 measured calls. The queued blocks use 50 launches per timing sample.

```sh
zig build replay-pairs-bin -Dcuda=true -Doptimize=fast
./zig-out/bin/replay-pairs > pairs.jsonl
python -B benchmarks/replay_pairs.py pairs.jsonl
```

Use `./zig-out/bin/replay-pairs.exe` on Windows. Choose a new output file. The [summary](../benchmarks/replay_pairs.py) reports pooled wall and event times and counts the pairs in which replay had a lower wall statistic. Each pair compares two blocks. The results can differ from comparing pooled samples. Keep these diagnostics separate from the three release runs.

To isolate the kernel choice, alternate two graph-enabled requests, one with cuBLASLt and one with packed weights. This checks queued batches 1 and 16 and host batch 64, all at width 128. The worker fails if the intended kernels are unavailable. The command writes 20 pairs per workload. The summary reports pooled times for both paths and how often the new kernel was faster within a pair. Supply multiple matching JSONL files to the summary command to pool complete processes. It reports how often the packed kernel was faster and the median percentage change across individual pairs. It rejects duplicate timing sets.

```sh
./zig-out/bin/replay-pairs --dense128 > kernels.jsonl
python -B benchmarks/replay_pairs.py kernels.jsonl --dense128
```

To compare a cuBLASLt product and separate shortcut add with a single residual kernel, use the following commands. Both paths use graph replay. The worker covers host, resident and queued requests at batch 16 and width 128.

```sh
./zig-out/bin/replay-pairs --residual128 > residual.jsonl
python -B benchmarks/replay_pairs.py --residual128 residual.jsonl
```

To isolate [latency tuning](CUDA.md), compare grouped tuning against single-call tuning for 1024 square, and the first heuristic against single-call tuning for batch 256 at width 2048. Both square modes reuse the same two prepared models. The direct control calls cuBLASLt directly and the resident paths use replay. The verifier checks selection, workspace, pairing and consistent reuse across blocks.

```sh
./zig-out/bin/replay-pairs --latency > tuning.jsonl
python -B benchmarks/replay_pairs.py --latency tuning.jsonl
```

Use `--split-k` to compare the same 256 × 2048 resident request with both models tuned for single-call latency. The baseline disables the additional candidate. Both use one replay, the original event pair and a completion wait per sample. The verifier includes fallback in pooled results and counts paired wins only for processes that selected the additional candidate. Pass multiple output files to aggregate independent processes.

```sh
./zig-out/bin/replay-pairs --split-k > split.jsonl
python -B benchmarks/replay_pairs.py --split-k split.jsonl
```

The `--submission` probe measures ordinary and adaptive single-call graph replay on the same tuned 256 × 2048 model. Both requests have their own stream and buffers. Every four pairs include two with 10 ms of idle time before each block’s warmups, then two with no added delay. Each condition covers both orders. This isolates the effect of restarting after idle time. The standard matrix has no added idle interval. The verifier checks that the algorithm and workspace match and that cumulative counters include all warmups.

```sh
./zig-out/bin/replay-pairs --submission > events.jsonl
python -B benchmarks/replay_pairs.py --submission events.jsonl
```

Use `--tails` to compare the original single handoff and 8 MiB search with the bounded handoff sequence and 10 MiB search. This diagnostic prepares two models, checks eligibility and selection on each side, and follows the same alternating order and idle conditions as `--submission`. Each side retains all calls, including any fallback. The reported change covers both policy changes together.

```sh
./zig-out/bin/replay-pairs --tails > tails.jsonl
python -B benchmarks/replay_pairs.py --tails tails.jsonl
```

Use `--width128` for 20 alternating pairs per case. Batches 1 and 4 share the same packed model and compare ordinary transfers against mapped output. The 256-row resident case compares the original fused cuBLASLt product against the packed kernel. Both sides use replay, single calls and the same two event records. The verifier checks actual kernel choice and mapped bytes, then reports wall and event medians, p95 and p99. Pass more JSONL files to combine complete processes.

```sh
./zig-out/bin/replay-pairs --width128 > narrow.jsonl
python -B benchmarks/replay_pairs.py --width128 narrow.jsonl
```

To isolate host submission overhead, compare 50 separate graph launches with the same 50 kernel executions using the queue. The five cases cover batches 1, 4, 16 and 64 and the residual block.

```sh
./zig-out/bin/replay-pairs --queue > queue.jsonl
python -B benchmarks/replay_pairs.py --queue queue.jsonl
```

### Investigating timing order

For a supplementary run, use `python -B benchmarks/qualify.py diagnostic.json --processes 5 --balanced`. This changes only the batch sweep. Each mode runs ten blocks of 100 measured calls. The five rotations and their reversals place each mode in every position twice. Each block uses 20 warmups and verifies its final result. The 200 warmups per mode and the extra transitions can both affect timing. Avoid attributing differences to order alone.

Replay with `python -B benchmarks/qualify.py diagnostic.json --summarize`. The collector checks the recorded order in every process and applies the same numeric thresholds. The GPU workflow accepts only standard runs for release. Preserve both sets of measurements when diagnosing an issue.

## Recovery and rollback

Run both [recovery drills](RECOVERY.md). The [recovery worker](../src/recovery.zig) verifies a real CUDA prediction. In default mode it simulates a fault. On a second request its local CUDA function table waits for genuine completion and injects context-loss status 709 only after a successful wait. It checks that the failed request cannot expose its output or be reused, reports a structured diagnostic and exits with code 75. No GPU reset occurs. An actual CUDA error during this drill is a failure.

With `--destroy-context`, the worker creates a private context, verifies stream ownership, drains the work and destroys that context in a helper thread. It must observe driver error 709 and an actual runtime failure, block output and reuse, and exit with code 76. The desktop's primary context is untouched.

The [recovery supervisor](../scripts/recovery.py) checks the selected failure and starts a new process with CUDA disabled. It verifies the CPU result, then launches another fresh process to confirm CUDA execution. A real service should isolate the failed worker, disable the suspect backend, validate the replacement, and follow the [rollback procedure](PACKAGING.md#disable-cuda-and-roll-back) if the new version fails. The drill does not establish recovery from a real driver reset.

Before deploying, [rehearse a signed rollback](PACKAGING.md#rehearse-a-signed-rollback) on a clean host. Verify both packages against a separately trusted signer policy and confirm that an unauthorized change, even with a rewritten checksum, fails before installation. Keep the prior version's directory intact until the new deployment has passed its application checks.

## Compatibility and automation

C ABI 1 retains the v0.5 function signatures, status codes and ownership rules in [the public header](../include/zig_ml.h). Breaking changes require a new ABI version. Recreate handles when upgrading or rolling back. The [ONNX subset](DEPLOY.md#supported-files) stays fixed. Zig source callers should pin the tested commit and toolchain. Package format 1 uses the [verification and signing procedure](PACKAGING.md).

[Hosted checks](../.github/workflows/zig.yml) run on pushes and pull requests. They cover CPU execution, CUDA compilation and Python tests. The [nightly CUDA workflow](../.github/workflows/gpu.yml) has separate opt-ins for trusted Windows and Linux x64 GPU runners. Follow [the runner guide](GPU_CI.md) to provision each environment, enable scheduled smoke and recovery checks and collect evidence. For release candidates, select both `full_day` and `performance` on an isolated machine. The matrix runs after the worker exits.
