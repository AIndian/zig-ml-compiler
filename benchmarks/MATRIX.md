# v1.0 release qualification

> This report uses the December 23 threshold of 68/75. The [December 24 results](LATENCY.md) use the current requirement of 70/75 with normal scheduling verified for each worker.

December 23, 2026 · [Initial implementation](https://github.com/AIndian/zig-ml-compiler/tree/810b784) · [Revised calibration](https://github.com/AIndian/zig-ml-compiler/tree/80f8a17) · [Qualification guide](../docs/QUALIFICATION.md) · [Earlier stress and performance report](V10.md)

**Release on hold.** The [revised build](v1.0-matrix.json) met the latency target for all 15 shape medians. It passed 65 of 75 individual trials, three short of the 68 needed. Both large GPU products exceeded the 90% throughput target. A [repeat on one logical CPU](v1.0-matrix-pinned.json) passed 70/75 trials. A [separate diagnostic](v1.0-matrix-balanced.json) varied the measurement order and passed 74/75.

The four runs recorded **2,080,000 timed calls** in total. Each run used five processes and 520,000 timed calls. The three standard runs each verified 384,800,840 output elements at the ends of the timed blocks. The diagnostic verified 591,037,640 because it checked more block endings. All numerical checks passed.

| Check | Original | Revised | Requirement |
| --- | ---: | ---: | ---: |
| Shapes within 10% of faster backend | 13/15 | 15/15 | ≥14/15 |
| Individual trials within 10% | 61/75 | 65/75 | ≥68/75 |
| Resident throughput vs direct cuBLASLt, width 1024 | 100.17% | 100.67% | ≥90% |
| Resident throughput vs direct cuBLASLt, width 4096 | 99.93% | 100.90% | ≥90% |

## Automatic device selection

The [first run](v1.0-matrix-before.json) found a problem with how the compiler chose between the CPU and GPU. Switching devices after every call during calibration made some CPU estimates much slower than sustained inference. For a batch of one with width 512, the first process estimated 36.6 µs on the CPU. Repeating CPU inference on the test data took a median 17.4 µs. The selector chose CUDA and the automatic path took 28.1 µs.

The [updated selector](../src/cuda/auto.zig) runs three passes and reverses device order each time. On each backend, six consecutive warmups precede nine timed predictions in each pass. The CPU and GPU results must agree at the end of every pass. An invalid result leaves the cache empty and selects CPU. A [regression test](../tests/optimization.zig) corrupts the last output of the first GPU block to check this behavior.

The test uses a different input from calibration and reloads the cached decision before measuring. The [roadmap](../ROADMAP.md#measurement-and-release-criteria) requires the automatic path to be within 10% of the faster eligible host path at least 90% of the time. The collector checks both the 15 shape medians and the 75 individual process decisions. For each process, divide the automatic median by the lower of its CPU and host-to-host GPU medians. Take the median of those five ratios for a shape. Changes below zero can occur when the automatic and explicit measurements of the same backend run at different times.

For a batch of one at width 512, median automatic latency fell from 27.3 to 17.3 µs. The selector chose CPU in all five revised trials. The original picked CUDA four times. At batch 16 and the same width, automatic latency fell from 42.45 to 29.9 µs. The improvement costs more at startup. Across all 75 trials, median setup with calibration rose from 3.42 to 8.21 ms. The slowest setup rose from 233.48 to 604.33 ms. Reuse the [cache](../docs/CUDA.md#choosing-a-device) across predictions or select a backend explicitly if startup latency dominates.

### Why individual trials missed

In a separate diagnostic, compare the standalone median for the chosen backend with the better standalone median in the same process. The selector picked the fastest backend 74 times, up from 62. The chosen backend was within 10% in 75 trials, up from 64. The release test still uses the actual automatic path.

All ten revised misses came from differences between the automatic path and a separate run of the chosen backend. Seven were CPU choices and three were GPU choices. For example, in the first process at batch 256 and width 128 the explicit CPU took 28.5 µs, the host GPU took 118.6 µs and automatic CPU took 41.1 µs. The CPU paths call the same compiled model. The measurements alone cannot separate dispatch overhead from effects of run order, CPU frequency, cache state or other work on the desktop.

### CPU affinity and measurement order

The [affinity experiment](v1.0-matrix-pinned.json) ran the same executable under the same thresholds. Only the collector and its children were restricted to logical CPU 4. All 15 shapes passed, and 70 of 75 individual trials passed. The large products reached 101.65% and 99.95% of direct throughput. The five failures included four CPU selections. A single repeat on a shared desktop cannot establish that affinity fixes the problem. The normal scheduling result remains the release decision.

Two shapes show a consistent order effect. At batch 256 with width 128 and batch 16 with width 512, both paths used CPU. In all 20 comparisons across these two revised runs, whichever CPU path ran first was slower. That explains why the apparent slowdown reverses sign when mode order changes. It does not identify the underlying cause.

### Balanced timing diagnostic

[Revision 7115258](https://github.com/AIndian/zig-ml-compiler/commit/7115258) added an optional [balanced sweep](../docs/QUALIFICATION.md#investigating-timing-order). It retained the selector, input data, sample count and numeric targets. It used normal Windows scheduling and ten blocks per sweep mode. Each mode appeared in every position twice. Each block started with 20 warmups, so warmup work increased tenfold. The extra warmups and more frequent switches prevent attributing the change to order alone.

| Run | Two affected shapes | All sweep trials | Width 1024 vs direct | Width 4096 vs direct |
| --- | ---: | ---: | ---: | ---: |
| Standard, normal scheduling | 6/10 | 65/75 | 100.67% | 100.90% |
| Standard, logical CPU 4 | 6/10 | 70/75 | 101.65% | 99.95% |
| Balanced, normal scheduling | 10/10 | 74/75 | 101.51% | 100.08% |

The diagnostic met all 15 shape targets. For the two affected shapes, the first CPU path was slower in 58 of 100 block pairs, faster in 32 and tied in 10. The median first-to-second ratio was 1.004. Across the ten process comparisons for these shapes, the automatic path ranged from 7.7% faster to 7.5% slower than the faster explicit path.

The one missed trial was batch 4 at width 512 in the first process. Calibration measured CPU at 73.5 µs and CUDA at 96.6 µs, so it cached a CPU decision. On the held-out data, automatic and explicit CPU each took 71.7 µs while the host GPU took 31.55 µs. The other four processes chose CUDA and met the target. Before release, repeat this case under controlled device load and check how long a cached decision remains representative.

Run `python -B benchmarks/qualify.py fresh-diagnostic.json --balanced --processes 5` to collect a new diagnostic. Replay this one with `python -B benchmarks/qualify.py benchmarks/v1.0-matrix-balanced.json --summarize`. The release workflow rejects diagnostic data. The tables below use standard runs with normal scheduling.

## Batch sweep

Pooled wall medians are in µs. Each model multiplies an M × K input by K × K weights and applies bias and ReLU. The final four columns show the number of GPU selections after the change, the median per-process auto latency overhead before and after, and how many of the five new decisions were within 10% of the faster eligible path.

| M | K | CPU | GPU host | Auto | Resident | Queued | GPU picks | Before | After | In target |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.400 | 33.550 | 0.400 | 14.900 | 6.857 | 0 | +0.0% | +0.0% | 5/5 |
| 4 | 128 | 1.400 | 38.600 | 1.400 | 14.800 | 6.942 | 0 | +0.0% | +0.0% | 5/5 |
| 16 | 128 | 2.300 | 41.900 | 2.400 | 15.100 | 7.047 | 0 | +0.0% | +4.3% | 4/5 |
| 64 | 128 | 9.600 | 48.700 | 10.100 | 18.600 | 10.713 | 0 | +0.0% | +3.1% | 3/5 |
| 256 | 128 | 30.600 | 119.60 | 32.000 | 19.400 | 10.040 | 0 | -24.1% | -24.7% | 3/5 |
| 1 | 512 | 17.400 | 34.100 | 17.300 | 16.500 | 9.195 | 0 | +54.8% | +0.0% | 5/5 |
| 4 | 512 | 69.800 | 28.200 | 40.000 | 17.100 | 8.002 | 5 | -1.0% | +1.1% | 4/5 |
| 16 | 512 | 36.100 | 47.900 | 29.900 | 20.200 | 15.237 | 0 | +20.8% | -27.3% | 3/5 |
| 64 | 512 | 114.80 | 119.20 | 114.80 | 20.500 | 15.352 | 1 | +4.0% | +0.0% | 5/5 |
| 256 | 512 | 460.20 | 196.30 | 195.80 | 22.100 | 16.384 | 5 | +0.1% | +0.0% | 5/5 |
| 1 | 2048 | 820.50 | 31.700 | 31.900 | 20.300 | 10.509 | 5 | +0.6% | +0.6% | 5/5 |
| 4 | 2048 | 3,285.80 | 41.700 | 44.200 | 24.600 | 17.002 | 5 | -6.2% | +4.4% | 4/5 |
| 16 | 2048 | 847.80 | 124.65 | 127.70 | 25.900 | 19.602 | 5 | -1.4% | +2.3% | 4/5 |
| 64 | 2048 | 3,141.55 | 202.70 | 199.10 | 28.500 | 21.043 | 5 | +1.8% | -0.3% | 5/5 |
| 256 | 2048 | 12,304.00 | 436.90 | 438.60 | 63.100 | 47.976 | 5 | -3.1% | -1.0% | 5/5 |

## Large GPU products

Throughput share is the median across processes of mean direct wall time divided by mean resident wall time. Values near 100% indicate similar sustained throughput. A ratio above 100% can reflect timing variation. Both products must reach 90%. The per-call latency columns use pooled wall medians in µs.

| Square width | CPU | GPU host | Resident | Direct | Queued | Share before | Share after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 9,105.65 | 653.45 | 56.200 | 56.200 | 44.031 | 100.17% | 100.67% |
| 4096 | First call only | 10,026.90 | 1,781.00 | 1,785.90 | 1,867.73 | 99.93% | 100.90% |

Resident timings for the revised build include event medians and the 95th and 99th percentiles of host wall time. Device bytes cover explicit allocations, including the maximum candidate workspace. CUDA context and library internals are excluded.

| Width | Event µs | Wall p95 µs | Wall p99 µs | Examples/s | Device bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 51.008 | 60.600 | 202.20 | 17,174,119 | 12,587,520 |
| 4096 | 1,773.70 | 2,406.10 | 2,605.10 | 2,171,351 | 201,347,072 |

## Other models and irregular products

Each cell is the pooled median in µs for the revised build.

| Workload | CPU | GPU host | Resident | Queued |
| --- | ---: | ---: | ---: | ---: |
| 3 × 5 × 7 | 0.024 | 28.600 | 14.200 | 6.697 |
| 17 × 127 × 131 | 4.100 | 36.200 | 18.100 | 8.507 |
| Two-layer demo | 0.006 | 48.000 | 18.700 | 13.677 |
| Three layers, 16 × 128 | 7.300 | 52.400 | 36.450 | 20.888 |
| Residual, 16 × 128 | 2.700 | 44.750 | 24.850 | 12.882 |

## How to read the measurements

The [Zig benchmark](../src/qualify.zig) exercises 22 workloads on Windows 11 build 26300, a Ryzen 7 9800X3D and a GeForce RTX 5090. The [hardware table](../docs/QUALIFICATION.md#tested-configurations) lists driver and library versions. All runs used Zig 0.17.1 fast mode, one host thread, FP32 and five independent processes. Each rotated the workload and mode order. The machine also drove the desktop display. Before and after timings came from separate sessions, so absolute changes may include load, clock and cache variation.

- **CPU** runs the compiled host model. **GPU host** submits pageable input and waits for the result in host memory. **Resident** keeps data on the GPU and waits for each prediction. **Queued** divides each 50-call group by 50. This measures sustained throughput under batching.
- **Auto** uses the cached decision for host inputs and outputs. **Direct** bypasses the graph walker and calls cuBLASLt. The direct and resident large products use identical weights, descriptors, fused bias and ReLU, algorithm, stream, workspace and buffers.
- Each mode warms up with 20 calls and measures 1,000. The CPU demo and tiny 3 × 5 × 7 case group 50 calls to exceed the Windows timer resolution. Warm performance excludes compilation, model preparation, calibration, the initial upload for resident runs and downloads for validation. Wall time includes synchronization. CUDA events measure work bracketed on the request stream.
- The driver checks the first CPU and GPU host predictions, then verifies every element of the last result from **each** timed mode. It fills output buffers with NaNs before timing. Dense products use an independent integer dot-product reference. Three layers use a scalar FP64 calculation and bounded integer weights. The two-layer demo must return `7.5` and `−2.5`.
- A shape `M × K × N` uses an `M × K` input and `K × N` weights. The 4,096-square case targets sustained GPU throughput. The CPU result is checked once per process and reported as a first call only. All other cases include warm CPU timings.

Opening CUDA took a median 50.60 ms in the revised build. The peak process working set reached 916.88 MiB. The table below separates the median first calls from GPU preparation and tuning. The resident timings above exclude all three costs.

| Square width | First CPU call, ms | GPU preparation, ms | First GPU host call, ms |
| ---: | ---: | ---: | ---: |
| 1024 | 11.39 | 15.22 | 0.935 |
| 4096 | 865.91 | 388.86 | 11.565 |

## Test results

On `80f8a17` and `7115258` the Windows CPU tests passed 32/32 in both debug and fast builds. CUDA builds passed 50/50 in each mode on Windows and Ubuntu under WSL2. Both systems passed the 22-case smoke test and all 29 Python tests on `7115258`. The [boundary test](../scripts/test_qualify.py) checks that 68/75 passes and 67/75 fails even if every shape median and every backend choice is within target. A three-second Windows Compute Sanitizer run on `810b784` recorded zero errors and zero leaked bytes.

The [one-minute Windows run](v1.0-windows-current.jsonl) on `80f8a17` verified 362,785 CPU and 725,570 GPU predictions with no fallback or outstanding tracked bytes. The peak working set grew by 303,104 bytes after warmup. The private-context drill also passed again on [Windows](v1.0-context-after.json) and [Linux](v1.0-linux-context-after.json).

## Recovery and deployment

The recovery and packaging evidence below comes from revision `810b784`. The subsequent calibration change affects the Zig automatic selector. The C callers choose a backend explicitly.

| Test | Windows | Ubuntu 24.04 under WSL2 |
| --- | --- | --- |
| Injected completion error | [Pass](v1.0-injected.json) | [Pass](v1.0-linux-injected.json) |
| Destroy a private context | [Pass](v1.0-context.json) | [Pass](v1.0-linux-context.json) |
| Signed CPU rollback to v0.5 | [Pass](v1.0-rollback-cpu.json) | [Pass](v1.0-linux-rollback-cpu.json) |
| Signed CUDA rollback to v0.5 | [Pass](v1.0-rollback-cuda.json) | [Pass](v1.0-linux-rollback-cuda.json) |

Both [private-context drills](../docs/RECOVERY.md) verified stream ownership and drained work. A helper thread destroyed only the worker's private context. The driver reported 709 and the runtime reported 201. The failed request rejected output access and reuse. The supervisor then verified predictions from separate replacement CPU and CUDA processes. The injection drill used a different exit code and did not count as real context destruction.

Each [rollback rehearsal](../scripts/rollback.py) built v0.5 and v1.0-dev from Git, signed both packages with a disposable key, removed the private key and verified both signatures. It rejected a modified archive even with a recomputed checksum. Hiding the GPU in a child process forced explicit CUDA to fail without predictions. CPU execution and a fresh installation of v0.5 both reproduced the demo. The signatures demonstrate a local test procedure and carry no production authorization.

The [original Windows 24-hour log](v1.0-stress.jsonl) still passes verification. It covers concurrent explicit CPU and CUDA requests. It does not exercise automatic selection or serve as a new full-day test of the revised selector. The [Linux smoke test](v1.0-linux-current.jsonl) lasted one minute. Both systems used the same physical GPU.

## Release decision

**Hold production release.** Repeat the automatic latency test on an isolated host and resolve the individual trial misses. This desktop cannot supply dedicated hardware evidence. The [scheduled GPU job](https://github.com/AIndian/zig-ml-compiler/actions/runs/51375405121) was skipped. Enable [trusted runners](../docs/GPU_CI.md) after provisioning and retain green evidence for each claimed configuration. A physical device failure with work in flight remains untested. Repeat the recovery and performance checks on isolated hardware. Verify both packages with the approved release identity and deployment policy before publishing. No production package or tag was published.

## Reproduce the tests

Use the [qualification procedure](../docs/QUALIFICATION.md) with a clean checkout, Zig 0.17.1, Python 3.12 or newer, OpenSSH and the [CUDA libraries](../docs/CUDA.md#setup-and-checks). Keep timing runs separate from other GPU jobs. Replace `python` with `py -3.13` or `python3` as appropriate. To reproduce the original comparison, use separate checkouts of `810b784` and `80f8a17` and fresh output files.

```sh
zig build recovery-bin stress-bin qualify-bin -Dcuda=true -Doptimize=fast
python -B scripts/recovery.py injected.json
python -B scripts/recovery.py context.json --destroy-context
python -B scripts/recovery.py context.json --destroy-context --summarize
python -B benchmarks/qualify.py fresh-matrix.json --processes 5 --enforce
```

To replay the [revised measurements](v1.0-matrix.json), run `python -B benchmarks/qualify.py benchmarks/v1.0-matrix.json --summarize --enforce` from the documentation checkout. Substitute `v1.0-matrix-before.json` for the original. Both return a nonzero exit code because they missed the individual dispatch target. The summary includes median, p95, p99, examples/s and CUDA event medians. Use [the signed rollback instructions](../docs/PACKAGING.md#rehearse-a-signed-rollback) with baseline `f8a9619` and both backend options.

To repeat the supplementary Windows affinity check with at least five logical CPUs, set `$zig` to the path of Zig 0.17.1 in PowerShell. This command changes only the new process and its children. The measured executable had SHA-256 `eb94fba58731012f1058fe34a1bc28ac72cbb98dd275a72286a5dc529736631d` before and after the repeat.

```powershell
@'
import ctypes, runpy, sys
sys.path.insert(0, 'benchmarks')
if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << 4)):
    raise ctypes.WinError()
runpy.run_path('benchmarks/qualify.py', run_name='__main__')
'@ | py -3.13 -B - pinned.json --zig $zig --processes 5 --enforce
```
