"""Collect and validate the v1.0 workload matrix. All timed work runs in Zig."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
from statistics import mean, median
import subprocess
import sys
import time

if __package__:
    from . import cuda_collect as common
else:
    import cuda_collect as common

CASES = [("tiny", 3, 5, 7), ("tiny", 17, 127, 131)]
CASES += [("sweep", m, k, k) for k in (128, 512, 2048) for m in (1, 4, 16, 64, 256)]
CASES += [("large", k, k, k) for k in (1024, 4096)]
CASES += [("demo", 2, 2, 1), ("three_layer", 16, 128, 128), ("residual", 16, 128, 128)]
BUILD = ["build", "qualify-bin", "-Dcuda=true", "-Doptimize=fast"]
MIN_RUNS = 5


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def modes(case):
    kind, m, _, _ = case
    if kind == "sweep":
        return ["cpu", "host", "auto", "resident", "queued"]
    if kind == "large":
        return ([] if m == 4096 else ["cpu"]) + ["host", "resident", "direct", "queued"]
    return ["cpu", "host", "resident", "queued"]


def execution_order(order, balanced):
    if not balanced:
        return order
    rotations = [common.rotate(order, i) for i in range(len(order))]
    return [mode for block in rotations + [block[::-1] for block in rotations] for mode in block]


def eligible_dense128(case, width128=False):
    kind, m, k, n = case
    return kind == "sweep" and k == n == 128 and m <= (256 if width128 else 64)


def eligible_tiny(case):
    kind, m, k, n = case
    return kind == "tiny" and m <= 32 and k <= 16 and n <= 16


def extra_parts(case):
    kind, m, k, n = case
    if kind == "large" and m == k == n == 1024:
        return 2
    if kind == "sweep" and k == n == 2048:
        return {16: 10, 64: 5}.get(m, 0)
    return 0


def latency_case(case, extended=False):
    kind, m, k, n = case
    return (kind in ("large", "sweep") and 2**29 <= m*k*n < 2**32) or (extended and extra_parts(case) != 0)


def validate_submission(record, expected, burst=False, guarded=False):
    if not expected and not guarded:
        require(record is None, "unexpected adaptive submission")
        return
    fields = {"local_calls", "worker_calls", "switches", "slow_starts"}
    require(isinstance(record, dict) and record.keys() == fields
            and all(type(n) is int and n >= 0 for n in record.values()), "invalid submission counters")
    # Two slow local starts arm a handoff. The last may still be pending.
    switches, workers = record["switches"], record["worker_calls"]
    maximum = 4 if burst else 1
    require(record["local_calls"] + workers == expected and switches - 1 <= workers <= maximum * switches
            and 2 * switches <= record["local_calls"] and 2 * switches <= record["slow_starts"] <= expected,
            "inconsistent submission totals")
    if burst and switches > 1:
        # All but the final sequence must have finished. Only a slow
        # helper start can shorten a completed sequence by up to three.
        completed = switches - 1
        early = min(completed, record["slow_starts"] - 2 * switches)
        require(workers >= maximum * completed - (maximum - 1) * early,
                "incomplete submission bursts")


def validate_guard(row, case, total):
    limit = 26500 if row["timed_replay"] else 37000 if case[0] == "sweep" and extra_parts(case) else 0
    require(type(row.get("guard_ns")) is int and row["guard_ns"] == limit and "guard" in row,
            "incorrect resident guard budget")
    guard = row["guard"]
    if not limit:
        require(guard is None, "unexpected resident guard")
        return False, 0
    fields = {"local_calls", "slow_calls", "trips", "recovery_calls", "remaining"}
    require(isinstance(guard, dict) and guard.keys() == fields
            and all(type(n) is int and n >= 0 for n in guard.values()), "invalid resident guard")
    trips, remaining = guard["trips"], guard["remaining"]
    require(guard["local_calls"] + guard["recovery_calls"] == total
            and 5 * trips <= guard["slow_calls"] <= guard["local_calls"]
            and guard["recovery_calls"] + remaining == 64 * trips and remaining <= 64,
            "inconsistent resident guard totals")
    return True, guard["recovery_calls"]


def validate_tuning(row, latency):
    t = row["tuning"]
    require(isinstance(t, dict), "missing cuBLASLt tuning")
    tail = row.get("tail_tuning", False)
    require(type(tail) is bool and (not tail or (latency and row.get("split_k_enabled") is True
            and "split_k_five_index" in t)), "missing tail tuning evidence")
    extended = row.get("extended_tuning", False)
    case = tuple(row["case"][field] for field in ("kind", "m", "k", "n")) if extended else None
    limit = (10 if tail and (not extended or latency_case(case)) else 8) << 20
    count, selected = t["count"], t["selected"]
    times = t["median_ns"][:count]
    workspace = t["workspace_bytes"][:count]
    require(type(count) is int and 1 <= len(times) == count == len(workspace) <= 4
            and all(type(ns) is int and ns > 0 for ns in times)
            and all(type(b) is int and 0 <= b <= limit for b in workspace)
            and type(selected) is int and 0 <= selected < count
            and workspace[selected] == row["workspace_bytes"], "invalid cuBLASLt selection")
    best = times.index(min(times))
    split = t.get("split_k_index")
    five = t.get("split_k_five_index")
    extra = t.get("extra_split_index")
    parts = t.get("extra_split_parts", 0)
    require(("extra_split_index" in t) == ("extra_split_parts" in t) == extended
            and type(parts) is int, "missing extended tuning evidence")
    if extra is None:
        require(parts == 0, "unexpected extra split parts")
    else:
        require(tail and type(extra) is int and 0 < extra < count and split is None and five is None
                and parts == extra_parts(case) > 0 and workspace[extra] >= parts * case[1] * case[3] * 4,
                "invalid extra split candidate")
    if row.get("split_k_enabled"):
        require(latency and "split_k_index" in t and "window_p95_ns" in t, "missing split-K evidence")
    if five is not None:
        require(tail and type(five) is int and five == count - 1 and split is not None
                and workspace[five] == 10 << 20, "invalid five-way split-K candidate")
    if split is not None:
        require(latency and row.get("split_k_enabled") is True and type(split) is int
                and split == (five if five is not None else count) - 1 and split > 0
                and row.get("case") == dict(kind="sweep", m=256, k=2048, n=2048)
                and workspace[split] >= 8 << 20, "invalid split-K candidate")
    tails = t.get("single_p95_ns", [])[:count]
    if latency:
        finalists = [i for i in range(count) if times[i]*100 <= times[best]*105]
        require(len(tails) == count and all(type(t) is int and (t > 0 if i in finalists else t == 0)
                                             for i, t in enumerate(tails)), "invalid single-call p95")
        if "window_p95_ns" in t:
            windows = t["window_p95_ns"][:count]
            require(len(windows) == count and all(len(values) == 3
                    and all(type(v) is int and (v > 0 if i in finalists else v == 0) for v in values)
                    and median(values) == tails[i] for i, values in enumerate(windows)),
                    "invalid p95 windows")
        best = min(finalists, key=lambda i: (tails[i], times[i], i))
    else:
        require(not any(tails), "unexpected single-call tuning")
    require(best == selected, "invalid cuBLASLt selection")


def validate_cpu_weights(decision, k, n):
    # Historical decisions may omit both fields. With the compact policy
    # the calibration must record the actual CPU layout, even when CUDA wins.
    if "cpu_packed_bytes" not in decision and "cpu_compact" not in decision:
        return
    compact = decision.get("cpu_compact", False)
    packed = decision.get("cpu_packed_bytes")
    require(type(compact) is bool, "invalid compact CPU weight flag")
    require(type(packed) is int and packed <= 1 << 20, "invalid packed CPU weight size")
    if compact:
        require(4 * k * n >= 64 << 10 and packed == 2 * k * n, "invalid compact CPU weight size")
    else:
        require(packed in (0, 4 * k * n), "invalid packed CPU weight size")


def validate_case(row, case, rep, balanced=False):
    kind, m, k, n = case
    require(row["case"] == dict(kind=kind, m=m, k=k, n=n), "missing or misordered workload")
    require((row["optimize"], row["threads"], row["precision"], row["warmups"])
            == ("fast", 1, "fp32", 20), "incorrect build or warmup count")
    require(min(row[x] for x in ("open_ns", "prepare_ns", "first_host_ns", "explicit_device_bytes")) > 0
            and row["first_cpu_ns"] >= 0, "invalid cold timing or allocations")
    # Prior matrices predate graph preparation. New records must report it
    # independently of both the first prediction and measured inference.
    if "replay" in row or "replay_prepare_ns" in row:
        require(row.get("replay") is True and type(row.get("replay_prepare_ns")) is int
                and row["replay_prepare_ns"] > 0, "invalid graph preparation")
    residual = row.get("residual128", False)
    require(type(residual) is bool and (not residual or
            (kind == "residual" and row.get("dense128") is True)), "invalid residual128 dispatch")
    # Older rows support batches through 64 and have no mapped host output.
    width128 = "mapped_output_bytes" in row
    if "dense128" in row:
        require(type(row["dense128"]) is bool and
                (not row["dense128"] or (eligible_dense128(case, width128) or residual) and row["workspace_bytes"] == 0),
                "invalid dense128 dispatch")
    tiny = row.get("tiny", False)
    require(type(tiny) is bool and (not tiny or (eligible_tiny(case) and row["workspace_bytes"] == 0)),
            "invalid tiny dispatch")
    captured = "captured_completion" in row
    if width128:
        mapped = row["mapped_output_bytes"]
        expected = 4 * m * n if not captured and kind == "sweep" and m <= 4 and row.get("dense128") else 0
        require("dense128" in row and type(mapped) is int and mapped == expected, "invalid mapped output bytes")
    if captured:
        require("timed_replay" in row and "staged_bytes" in row and
                row["captured_completion"] is (row["staged_bytes"] != 0), "invalid captured completion")
    if "staged_bytes" in row or "registered_bytes" in row:
        size = 4 * m * (k + n)
        require(row.get("replay") is True and type(row.get("staged_bytes")) is int
                and type(row.get("registered_bytes")) is int
                and row["staged_bytes"] == (size if size <= 4 << 20 and not row.get("mapped_output_bytes") else 0)
                and row["registered_bytes"] == (size if size > 4 << 20 else 0),
                "invalid host transfer sizes")
    if "timed_replay" in row:
        require(row.get("replay") is True and type(row["timed_replay"]) is bool
                and row["timed_replay"] is (tiny or row.get("dense128")), "invalid timed replay")
    if "queued_width" in row:
        width = 24 if captured and row.get("dense128") else 8
        require(row.get("replay") is True and row.get("queued_replay") is True
                and type(row["queued_width"]) is int and row["queued_width"] == width,
                "invalid FP32 queued replay")
    elif "queued_replay" in row:
        require(row.get("replay") is True and type(row["queued_replay"]) is bool and
                row["queued_replay"] is row.get("dense128"), "invalid queued replay")
    order = common.rotate(modes(case), rep + CASES.index(case))
    require([r["mode"] for r in row["results"]] == order, "incorrect mode order")
    # The original single-block records predate explicit mode_order.
    schedule = execution_order(order, balanced and kind == "sweep")
    require(row.get("mode_order", None if balanced else order) == schedule,
            "missing or incorrect timing block order")
    extended = row.get("extended_tuning", False)
    if "extended_tuning" in row:
        require(extended is True and "tail_tuning" in row, "invalid extended tuning policy")
    if "tail_tuning" in row:
        require(row["tail_tuning"] is latency_case(case, extended) and row.get("tune_latency") is row["tail_tuning"],
                "invalid tail tuning policy")
    if "submission" in row or "submission_threads" in row or "guard_ns" in row or "guard" in row:
        # Only single resident calls use the helper. Each balanced block warms up separately.
        total = 1000 + row["warmups"] * schedule.count("resident")
        guarded, recovery = validate_guard(row, case, total) if "guard_ns" in row or "guard" in row else (False, 0)
        expected = total if latency_case(case) else recovery
        require("submission" in row and type(row.get("submission_threads")) is int
                and row["submission_threads"] == (2 if guarded or expected else 1), "incorrect submission threads")
        validate_submission(row["submission"], expected, burst=guarded or row.get("tail_tuning", False), guarded=guarded)
    for result in row["results"]:
        mode = result["mode"]
        group = 50 if mode == "queued" or (mode == "cpu" and m <= 3 and k < 128) else 1
        wall, events = result["wall_ns"], result["event_ns"]
        require(result["checked"] == m*n, "wrong number of checked outputs")
        require(result["calls_per_sample"] == group and len(wall) == 1000 // group
                and len(events) == (0 if mode in ("cpu", "auto") else len(wall)),
                "invalid timing count")
        require(all(type(t) is int and t > 0 for t in wall)
                and all(type(t) is int and t >= 0 for t in events), "invalid timing")
    if kind == "sweep":
        d = row["decision"]
        require(d.get("dense128") is row.get("dense128"), "dense128 calibration and execution differ")
        require(d.get("replay") is row.get("replay"), "graph calibration and execution differ")
        require(d["cache_hit"] is True and d["reason"] == "measured"
                and min(d["cuda_ns"], d["cpu_ns"], row["calibration_ns"]) > 0
                and d["device"] == ("cuda" if d["cuda_ns"] < d["cpu_ns"] else "cpu"),
                "missing or inconsistent automatic selection")
        validate_cpu_weights(d, k, n)
        if "kernel_transfers" in d or "staged_bytes" in row:
            require("staged_bytes" in row and "direct_ns" in d and
                    d.get("kernel_transfers") is (row["staged_bytes"] >= 8192),
                    "inconsistent staged replay")
        if "stream_transfers" in d:
            require(type(d["stream_transfers"]) is bool and d["stream_transfers"] is d.get("kernel_transfers"),
                    "invalid automatic stream wait")
        # Older snapshots recorded only the winning GPU time. Check both
        # routes when the runner reports independent transfer measurements.
        fields = ("cpu_samples", "direct_samples", "staged_samples")
        initial = ("initial_cpu_ns", "initial_direct_ns", "initial_staged_ns")
        has_pilot = any(key in d for key in initial)
        has_counts = has_pilot or any(key in d for key in fields)
        if "direct_ns" in d or "staged_ns" in d or has_counts:
            size = 4 * m * (k + n)
            eligible = size <= (4 << 20 if "staged_bytes" in row else 1 << 20)
            direct, staged = d.get("direct_ns"), d.get("staged_ns")
            require(type(direct) is int and direct > 0 and "staged_ns" in d
                    and d.get("pinned_bytes") == (size if eligible else 0)
                    and ((type(staged) is int and staged > 0) if eligible else staged is None)
                    and d["cuda_ns"] == (min(direct, staged) if eligible else direct),
                    "inconsistent CUDA transfer calibration")
            if has_counts:
                require(not has_pilot or all(key in d for key in initial), "missing initial timing")
                cap = 2047 if has_pilot else 1023
                for key, pilot_key in zip(fields, initial):
                    count = d.get(key)
                    disabled = key == "staged_samples" and not eligible
                    require(type(count) is int and (count == 0 if disabled else 27 <= count <= cap),
                            "invalid calibration sample count")
                    if has_pilot:
                        time = pilot_key.removeprefix("initial_")
                        pilot = d[pilot_key]
                        require((pilot is None if disabled else type(pilot) is int and pilot > 0)
                                and (count > 27 or pilot == d[time]), "inconsistent initial timing")
        if captured:
            require(has_pilot and type(d.get("paired_transfers")) is bool, "missing transfer confirmation")
            pilots = [d[key] for key in initial if d[key] is not None]
            cutoff = min(pilots) * 3 // 2
            contenders = sum(p <= cutoff for p in pilots)
            share = (50_000_000 if contenders == len(pilots) else 43_750_000) // contenders
            paired = d["kernel_transfers"] and max(d["initial_staged_ns"], d["initial_direct_ns"]) <= min(cutoff, share // 3 // 27)
            require(d["paired_transfers"] is paired and
                    (not paired or all(30 <= d[key] <= 2046 for key in fields[1:])),
                    "invalid paired transfer confirmation")
        if "tuned_wide" in d or "split_parts" in d:
            wide = k >= 1024 and k % 4 == 0 and m % 128 == 0 and n % 128 == 0 and min(m, n) <= k // 2 and m * n * 16 <= 8 << 20
            parts = d.get("split_parts")
            extra = extra_parts(case) if extended else 0
            allowed = (0, extra) if extra else (0, 4, 5)
            wide = wide or extra != 0
            require(d.get("tuned_wide") is wide and type(parts) is int and parts in allowed
                    and (not parts or wide) and type(d.get("workspace_bytes")) is int
                    and m * n * parts * 4 <= d["workspace_bytes"] <= 8 << 20,
                    "invalid automatic wide tuning")
    latency = row.get("tune_latency", False)
    if "split_k_enabled" in row:
        require(row["split_k_enabled"] is latency, "invalid split-K policy")
    require(type(latency) is bool and (not latency or latency_case(case, extended)), "invalid latency tuning policy")
    if kind == "large" or latency:
        validate_tuning(row, latency)
    elif "tune_latency" in row:
        require(row["tuning"] is None, "unexpected tuning")


def worker_schedule(proc):
    """Read the worker's launch settings without modifying its scheduling."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = ctypes.c_void_p(proc._handle)
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        priority = kernel.GetPriorityClass(handle)
        if not priority:
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(platform="windows", process_mask=process.value, system_mask=system.value,
                    priority_class=priority)
    if sys.platform.startswith("linux"):
        return dict(platform="linux", affinity=sorted(os.sched_getaffinity(proc.pid)),
                    online=os.sysconf("SC_NPROCESSORS_ONLN"), policy=os.sched_getscheduler(proc.pid),
                    nice=os.getpriority(os.PRIO_PROCESS, proc.pid))
    return None


def normal_schedule(record):
    """Require full CPU availability and normal priority. Reject restricted cpusets."""
    if not isinstance(record, dict):
        return False
    if record.get("platform") == "windows":
        mask = record.get("process_mask")
        return (type(mask) is int and mask > 0 and mask == record.get("system_mask")
                and record.get("priority_class") == 0x20)  # NORMAL_PRIORITY_CLASS
    if record.get("platform") == "linux":
        cpus = record.get("affinity")
        return (isinstance(cpus, list) and len(cpus) > 0 and len(cpus) == record.get("online")
                and all(type(c) is int and c >= 0 for c in cpus) and cpus == sorted(set(cpus))
                and record.get("policy") == 0 and record.get("nice") == 0)  # SCHED_OTHER
    return False


def collect(zig, repetitions, balanced=False):
    output = common.output
    require(repetitions >= MIN_RUNS, "need at least five independent processes")
    require(not output("git", "status", "--porcelain", "--", "build.zig", "build.zig.zon", "src",
                       "benchmarks/qualify.py", "benchmarks/cuda_collect.py"), "commit the sources first")
    meta = dict(revision=output("git", "rev-parse", "HEAD"), os=platform.platform(), zig=output(zig, "version"),
                processor=common.cpu_name(), build=BUILD, processes=repetitions, balanced=balanced, replay=True,
                tune_latency=True, latency_windows=3, queued_replay=True, queued_width=8, split_k=True, adaptive_submission=True,
                tail_tuning=True, width128=True, compact_weights=True, kernel_transfers=True, timed_replay=True,
                captured_completion=True, packed_queue_width=24, auto_wide=True, extended_tuning=True,
                stream_transfers=True, guarded_submission=True,
                gpu_snapshot_fields=["utilization_percent", "used_MiB", "temperature_C"])
    if shutil.which("nvidia-smi"):
        meta["gpus"] = output("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                              "--format=csv,noheader").splitlines()
    start = time.monotonic_ns()
    subprocess.run([zig, *BUILD], cwd=common.ROOT, check=True)
    meta["build_ns"] = time.monotonic_ns() - start
    exe = common.ROOT / "zig-out/bin" / ("qualify.exe" if os.name == "nt" else "qualify")
    runs = []
    for rep in range(repetitions):
        load = common.gpu_snapshot()
        rows = []
        peak = 0
        command = [exe, str(rep)] + (["--balanced"] if balanced else [])
        with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
            try:
                scheduling = worker_schedule(proc)
                for line in proc.stdout:
                    row = json.loads(line)
                    case = CASES[(len(rows) + rep*5) % len(CASES)]
                    validate_case(row, case, rep, balanced)
                    require("mapped_output_bytes" in row, "missing mapped output bytes")
                    require("queued_width" in row, "missing FP32 queued replay width")
                    require("staged_bytes" in row, "missing host transfer sizes")
                    require("timed_replay" in row, "missing timed replay")
                    require("captured_completion" in row, "missing captured completion")
                    require("tiny" in row, "missing tiny dispatch")
                    require(row.get("extended_tuning") is True, "missing extended tuning")
                    require("guard_ns" in row and "guard" in row, "missing resident guard")
                    if eligible_tiny(case):
                        meta.setdefault("tiny", row["tiny"])
                    if case[0] == "sweep":
                        require("tuned_wide" in row["decision"], "missing automatic wide tuning")
                        require("stream_transfers" in row["decision"], "missing automatic stream wait")
                        require("cpu_compact" in row["decision"], "missing compact CPU weight flag")
                    if eligible_dense128(case, meta["width128"]):
                        meta.setdefault("dense128", row["dense128"])
                    if case[0] == "residual":
                        meta.setdefault("residual128", row["residual128"])
                    rows.append(row)
                    if sys.platform.startswith("linux"):
                        try:
                            for entry in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                                if entry.startswith("VmHWM:"):
                                    peak = max(peak, int(entry.split()[1])*1024)
                        except (FileNotFoundError, ProcessLookupError):
                            pass
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
            peak = common.peak_bytes(proc) or peak
        require(len(rows) == len(CASES), "worker ended early")
        runs.append(dict(round=rep, gpu_before=load, process_peak_bytes=peak, rows=rows,
                         scheduling=scheduling))
        print(f"Verified process {rep+1}/{repetitions}", flush=True)
    return dict(metadata=meta, runs=runs)


def stats(values):
    ordered = sorted(values)
    return dict(median=median(ordered), p95=ordered[math.ceil(.95*len(ordered))-1],
                p99=ordered[math.ceil(.99*len(ordered))-1])


def dispatch_ratios(row, results):
    """Compare the observed auto path and the selected backend in isolation."""
    cpu = median(results["cpu"]["wall_ns"])
    host = median(results["host"]["wall_ns"])
    faster = min(cpu, host)
    selected = host if row["decision"]["device"] == "cuda" else cpu
    return median(results["auto"]["wall_ns"]) / faster, selected / faster


def uses_replay(data):
    # The first replay-enabled worker predated the top-level metadata flag.
    first = data["runs"][0]["rows"][0]
    replay = data["metadata"].get("replay", "replay" in first)
    require(type(replay) is bool, "invalid graph replay metadata")
    return replay


def summarize(data, *, release=False):
    runs, meta = data["runs"], data["metadata"]
    balanced = meta.get("balanced", False)
    require(type(balanced) is bool, "invalid timing protocol")
    require(len(runs) == meta["processes"] >= MIN_RUNS, "missing processes")
    grouped = {case: [] for case in CASES}
    gpu = runs[0]["rows"][0]["gpu"]
    replay = uses_replay(data)
    if "dense128" in meta:
        require(type(meta["dense128"]) is bool, "invalid dense128 metadata")
    if "residual128" in meta:
        require(type(meta["residual128"]) is bool and "dense128" in meta, "invalid residual128 metadata")
    if "tune_latency" in meta:
        require(meta["tune_latency"] is True, "invalid latency tuning metadata")
    if "latency_windows" in meta:
        require(type(meta["latency_windows"]) is int and meta["latency_windows"] == 3
                and meta.get("tune_latency") is True, "invalid latency window count")
    if "queued_replay" in meta:
        require(meta["queued_replay"] is True and replay and "dense128" in meta, "invalid queued replay metadata")
    if "queued_width" in meta:
        require(meta.get("queued_replay") is True and type(meta["queued_width"]) is int
                and meta["queued_width"] == 8, "invalid FP32 queued replay metadata")
    if "split_k" in meta:
        require(meta["split_k"] is True and meta.get("latency_windows") == 3, "invalid split-K metadata")
    if "adaptive_submission" in meta:
        require(meta["adaptive_submission"] is True and replay and meta.get("tune_latency") is True,
                "invalid adaptive submission metadata")
    if "tail_tuning" in meta:
        require(meta["tail_tuning"] is True and meta.get("split_k") is True
                and meta.get("adaptive_submission") is True, "invalid tail tuning metadata")
    if "width128" in meta:
        require(meta["width128"] is True and meta.get("replay") is True and meta.get("tail_tuning") is True
                and meta.get("queued_replay") is True and "dense128" in meta, "invalid width128 metadata")
    if "compact_weights" in meta:
        require(meta["compact_weights"] is True, "invalid compact_weights metadata")
    if "kernel_transfers" in meta:
        require(meta["kernel_transfers"] is True and replay and meta.get("queued_width") == 8,
                "invalid kernel transfer metadata")
    if "timed_replay" in meta:
        require(meta["timed_replay"] is True and meta.get("kernel_transfers") is True,
                "invalid timed replay metadata")
    if "captured_completion" in meta or "packed_queue_width" in meta:
        require(meta.get("captured_completion") is True and meta.get("timed_replay") is True
                and type(meta.get("packed_queue_width")) is int and meta["packed_queue_width"] == 24,
                "invalid captured completion metadata")
    if "guarded_submission" in meta:
        require(meta["guarded_submission"] is True and meta.get("extended_tuning") is True
                and meta.get("timed_replay") is True, "invalid resident guard metadata")
    if "stream_transfers" in meta:
        require(meta["stream_transfers"] is True and meta.get("kernel_transfers") is True,
                "invalid automatic stream metadata")
    if "extended_tuning" in meta:
        require(meta["extended_tuning"] is True and meta.get("auto_wide") is True,
                "invalid extended tuning metadata")
    if "tiny" in meta:
        require(type(meta["tiny"]) is bool and meta.get("timed_replay") is True, "invalid tiny metadata")
    if "auto_wide" in meta:
        require(meta["auto_wide"] is True and meta.get("captured_completion") is True,
                "invalid automatic wide tuning metadata")
    calls = 0
    for rep, run in enumerate(runs):
        require(run["round"] == rep and run["process_peak_bytes"] > 0, "invalid repetition or peak memory")
        for case, row in zip(common.rotate(CASES, rep*5), run["rows"], strict=True):
            require(("replay" in row) == replay, "inconsistent graph replay records")
            require(("queued_replay" in row) == ("queued_replay" in meta), "inconsistent queued replay records")
            require(("queued_width" in row) == ("queued_width" in meta), "inconsistent FP32 queued replay records")
            require(("staged_bytes" in row) == ("kernel_transfers" in meta), "inconsistent host transfer records")
            require(("timed_replay" in row) == ("timed_replay" in meta), "inconsistent timed replay records")
            require(("tiny" in row) == ("tiny" in meta) and
                    row.get("tiny", False) is (meta.get("tiny", False) and eligible_tiny(case)),
                    "inconsistent tiny records")
            require(("captured_completion" in row) == ("captured_completion" in meta),
                    "inconsistent captured completion records")
            if case[0] == "sweep":
                require(("tuned_wide" in row["decision"]) == ("auto_wide" in meta),
                        "inconsistent automatic wide tuning records")
                require(("stream_transfers" in row["decision"]) == ("stream_transfers" in meta),
                        "inconsistent automatic stream records")
            require(("split_k_enabled" in row) == ("split_k" in meta), "inconsistent split-K records")
            require(("submission" in row) == ("adaptive_submission" in meta), "inconsistent submission records")
            require(("guard" in row) == ("guard_ns" in row) == ("guarded_submission" in meta),
                    "inconsistent resident guard records")
            require(("tail_tuning" in row) == ("tail_tuning" in meta), "inconsistent tail tuning records")
            require(("extended_tuning" in row) == ("extended_tuning" in meta),
                    "inconsistent extended tuning records")
            require(("mapped_output_bytes" in row) == ("width128" in meta), "inconsistent mapped output records")
            require(("tune_latency" in row) == ("tune_latency" in meta)
                    and row.get("tune_latency", False) is (meta.get("tune_latency", False)
                    and latency_case(case, meta.get("extended_tuning", False))),
                    "inconsistent latency tuning records")
            residual = meta.get("residual128", False) and case[0] == "residual"
            require(("residual128" in row) == ("residual128" in meta)
                    and row.get("residual128", False) is residual, "inconsistent residual128 records")
            packed = residual or meta.get("dense128", False) and eligible_dense128(case, meta.get("width128", False))
            require(("dense128" in row) == ("dense128" in meta) and
                    ("dense128" not in row or row["dense128"] is packed), "inconsistent dense128 records")
            validate_case(row, case, rep, balanced)
            if case[0] == "sweep":
                decision = row["decision"]
                require(("cpu_compact" in decision) == ("compact_weights" in meta),
                        "inconsistent compact CPU weight records")
                if "compact_weights" in meta and grouped[case]:
                    require(decision["cpu_compact"] is grouped[case][0]["decision"]["cpu_compact"],
                            "compact CPU choice changed between workers")
            if row.get("tune_latency"):
                require(("window_p95_ns" in row["tuning"]) == ("latency_windows" in meta),
                        "inconsistent latency windows")
            require(row["gpu"] == gpu and row["zig"] == meta["zig"], "device or toolchain changed")
            grouped[case].append(row)
            calls += 1000 * len(row["results"])

    matches = instances = decisions = 0
    fastest = close = misses_on_close = 0
    rates = []
    print("Timing protocol", "balanced sweep diagnostic" if balanced else "standard")
    print("Pooled wall time per call in microseconds, median/p95/p99, examples per second")
    for case, rows in grouped.items():
        print(*case)
        results = [{r["mode"]: r for r in row["results"]} for row in rows]
        for mode in modes(case):
            samples = [r[mode] for r in results]
            values = [t / item["calls_per_sample"] for item in samples for t in item["wall_ns"]]
            event = [t / item["calls_per_sample"] for item in samples for t in item["event_ns"]]
            summary = stats(values)
            print(" ", mode, *(round(t/1e3, 4) for t in summary.values()), round(case[1]*1e9/mean(values)),
                  "event median us", round(median(event)/1e3, 4) if event else "-")
        if case[0] == "sweep":
            # Only measured auto latency governs release. The standalone
            # timing helps identify where to investigate a miss.
            pairs = [dispatch_ratios(row, r) for row, r in zip(rows, results, strict=True)]
            ratios = [actual for actual, _ in pairs]
            fastest += sum(choice == 1 for _, choice in pairs)
            close += sum(choice <= 1.10 for _, choice in pairs)
            misses_on_close += sum(actual > 1.10 and choice <= 1.10 for actual, choice in pairs)
            matches += median(ratios) <= 1.10
            instances += sum(value <= 1.10 for value in ratios)
            decisions += len(rows)
            print("  auto/faster median", round(median(ratios), 4),
                  "GPU choices", sum(row["decision"]["device"] == "cuda" for row in rows))
        if case[0] == "large":
            ratio = median(mean(r["direct"]["wall_ns"]) / mean(r["resident"]["wall_ns"]) for r in results)
            rates.append(ratio)
            print("  resident/direct throughput", round(ratio, 4))
    sweep = sum(s[0] == "sweep" for s in CASES)
    print("Chosen backend in isolation, fastest", fastest, "within 10%", close, "of", decisions,
          "auto misses despite a choice within 10%", misses_on_close)
    print("Timed calls", calls, "within 10% of faster backend", matches, "/", sweep, "shapes and",
          instances, "/", decisions, "individual decisions")
    print("Peak working set bytes", max(run["process_peak_bytes"] for run in runs),
          "peak explicit GPU bytes", max(r["explicit_device_bytes"] for run in runs for r in run["rows"]))
    passed = matches / sweep >= .90 and instances / decisions >= .90 and min(rates) >= .90
    if release:
        normal = sum(normal_schedule(run.get("scheduling")) for run in runs)
        standard = meta.get("balanced") is False
        required = 14 * len(runs)  # 15 decisions per worker, 70 of 75 for the standard five.
        print(f"Standard timing {standard}, normal scheduling {normal}/{len(runs)} workers, "
              f"individual latency passes {instances}/{decisions} (minimum {required})")
        passed = passed and standard and normal == len(runs) and instances >= required
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--processes", type=int, default=MIN_RUNS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--balanced", action="store_true",
                        help="Diagnostic run with ten counterbalanced blocks per sweep mode")
    parser.add_argument("--enforce", action="store_true", help="Exit nonzero on a performance target miss")
    parser.add_argument("--release", action="store_true",
                        help="Enforce standard timing, normal scheduling and at least 70/75 latency passes")
    args = parser.parse_args()
    if args.release and args.balanced:
        parser.error("Release qualification requires the standard timing protocol")
    if args.summarize:
        if args.balanced:
            parser.error("The saved file determines the timing protocol")
        data = json.loads(args.file.read_bytes())
    else:
        zig = shutil.which(args.zig)
        if not zig or args.file.exists():
            parser.error("Use a valid Zig executable and a new output file")
        data = collect(str(Path(zig).resolve()), args.processes, args.balanced)
        with args.file.open("x", encoding="utf-8", newline="\n") as f:
            print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=f)
    passed = summarize(data, release=args.release)
    label = "Balanced diagnostic targets" if data["metadata"].get("balanced") else "Matrix performance targets"
    if args.release:
        label = "Release performance targets"
    print(label, "PASS" if passed else "HOLD")
    if (args.enforce or args.release) and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
