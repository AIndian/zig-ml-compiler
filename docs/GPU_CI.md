# CUDA checks on trusted runners

The [CUDA workflow](../.github/workflows/gpu.yml) runs a short test every day at 08:37 UTC and accepts [manual runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) on `main`. It is disabled until a maintainer enables a platform. A skipped run supplies no GPU evidence. The [hosted checks](../.github/workflows/zig.yml) still run on pushes and pull requests.

## Prepare an isolated runner

1. Use a dedicated x86-64 Windows or Linux host with one visible NVIDIA GPU. Give the runner account access to the device, a writable build directory and the GitHub Actions service. Keep personal files, production credentials and release signing keys off the machine.
2. Restrict runner access to trusted revisions of `AIndian/zig-ml-compiler/.github/workflows/gpu.yml@refs/heads/main`. Use [runner group restrictions](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/manage-access) where available and protect changes to `main`. Only enable a runner if unauthorized workflows cannot target it. [GitHub's runner security guidance](https://docs.github.com/en/actions/reference/security/secure-use) explains why branch checks inside a workflow alone cannot protect the host from other jobs.
3. Install a current GitHub Actions runner with the default [platform labels](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/apply-labels) plus `zigml-cuda`. Use the same account and PATH for preflight and the runner service. Install Git with Bash, [the pinned Zig version](../.zigversion), CUDA 13 with the [runtime libraries](CUDA.md#setup-and-checks), `nvcc`, `compute-sanitizer` and `nvidia-smi`. Windows uses `py -3.13` and Git Bash. Linux uses `python3` version 3.12 or later and Bash.
4. Run the [local qualification checks](QUALIFICATION.md#run-a-qualification-check) before enabling a repository variable. Confirm the driver allows destruction of a **private worker context**. The workflow never requests a device reset.

| Repository variable | Required labels | Value to enable |
| --- | --- | --- |
| `ENABLE_GPU_CI` | `self-hosted`, `windows`, `x64`, `zigml-cuda` | `true` |
| `ENABLE_LINUX_GPU_CI` | `self-hosted`, `linux`, `x64`, `zigml-cuda` | `true` |

Enable each variable only for a provisioned platform. Set it to `false` or remove it to skip that platform in subsequent runs. The workflow checks out the triggering commit with read-only repository access and no persisted credentials. It pins both actions to commits. No runner registration, settings change or release publication occurs in the workflow.

## Run and inspect a candidate

In **Actions → Nightly CUDA checks → Run workflow**, choose `main` and leave `full_day` unchecked for the first run. A nightly or manual smoke job has 45 minutes for setup and validation. It runs Python tests, GPU-enabled Zig tests in debug and fast mode, a three-second Compute Sanitizer pass, simulated and private-context recovery drills, and a 60-second CPU and CUDA test with six checkpoints. The eight-model worker requires actual packed-kernel execution on the three 128-wide dense models and the 16 × 128 residual block. Confirm the runner permits PTX compilation. See the [stress checks](QUALIFICATION.md#what-runs-for-a-day).

Select `performance` on a dedicated machine to run the [22-case matrix](QUALIFICATION.md#performance-qualification) three times in succession after recovery and stress. This gives the smoke job a 90-minute timeout. Every run needs standard timing, normal scheduling on all five workers, at least 70 of 75 latency trials, 14 of 15 shape medians and both large GPU throughput targets. The [repeatability check](../benchmarks/check_streak.py) verifies the triggering revision and matching environment and rejects reused trial samples. This option is off for regular nightly smoke checks.

Before approving a candidate, compare the three saved matrices to the prior three from the same runner with the [GPU latency comparison](QUALIFICATION.md#comparing-gpu-latency). Review any repeated slowdowns alongside the CUDA event times. This comparison runs offline and requires both sets of artifacts.

For a release candidate select both `full_day` and `performance`. The same checks run with one continuous 86,400-second workload in place of the smoke test. Reserve 26 hours per platform. Windows and Linux jobs run one at a time, since a WSL2 guest can share its host's GPU. Each enabled platform must pass independently. Do not time performance benchmarks alongside the stress test.

The [self-hosted job limit](https://docs.github.com/en/actions/reference/limits) permits the 1,560-minute job timeout. The stress command uses the job timeout without an explicit step timeout. The [GitHub token lifetime](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idtimeout-minutes) can be shorter than a full run. Checkout occurs first. Check artifact delivery on the actual runner before relying on it. No remote publication or authenticated Git operations follow the workload.

## Verify the evidence

Open the run summary and download the artifact named `cuda-<platform>-<run ID>-<attempt>`. The workflow requests 30 days of retention and attempts to save available diagnostics after a failure. A cancelled job or a runner outage may leave only a partial record. Preserve the evidence from successful release checks with the approved revision before it expires.

| File | Check |
| --- | --- |
| `versions.json` | Match the checkout, OS, architecture, Zig, Python, toolkit, sanitizer, GPU model and driver to the intended configuration. |
| `memcheck.log` | Confirm the sanitizer step passed and reported zero errors and leaked bytes. |
| `recovery.json` and `context.json` | Check the simulated failure and actual private-context destruction separately, including process replacement and backend selection. |
| `matrix-1.json`, `matrix-2.json`, `matrix-3.json` and `performance.txt` | When performance was selected, recheck all three consecutive runs and require an independent pass in each. |
| `stress.jsonl` and `summary.json` | Compare the log and recomputed summary. The daily test needs 1,440 checkpoints, a clean exit, zero outstanding tracked allocations and no fallback. |

Run these commands from the recorded checkout with the artifact extracted into `evidence`. Use `py -3.13` on Windows in place of `python3`. Omit `--require-day` only for a smoke run.

```sh
python3 -B scripts/soak.py evidence/stress.jsonl --verify --require-day
python3 -B scripts/recovery.py evidence/recovery.json --summarize
python3 -B scripts/recovery.py evidence/context.json --summarize --destroy-context
```

With `performance` selected, also run the following command in Bash.

```sh
python3 -B benchmarks/check_streak.py --revision "$(git rev-parse HEAD)" evidence/matrix-1.json evidence/matrix-2.json evidence/matrix-3.json
```

The workflow checks the stress and recovery logs against the triggering SHA and SHA-256 of each built executable. Require successful verification, complete artifacts and green jobs on each claimed platform. If a full run is interrupted or any evidence is missing, retain the failure record and repeat the entire run. The [release criteria](../ROADMAP.md#measurement-and-release-criteria) also require separate performance evidence.
