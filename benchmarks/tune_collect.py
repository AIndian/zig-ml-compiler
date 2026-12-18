"""Collect or recheck v0.4 tuning measurements. All timed loops run in Zig."""
import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

if __package__:
    from . import cuda_collect as common
else:
    import cuda_collect as common


SHAPES = [(64, 128, 128), (512, 128, 128), (192, 512, 512)]
MODES = ["cpu", "host", "auto", "resident", "tuned", "direct", "replay", "half",
         "half_replay", "tuned_zero", "tuned_host", "half_host"]
BUILD = ["build", "tune-bench-bin", "cuda-run-bin", "-Dcuda=true", "-Doptimize=fast"]


def validate(rows, rep):
    if [tuple(row["shape"]) for row in rows] != common.rotate(SHAPES, rep):
        raise ValueError("Missing or out-of-order shapes")
    for row in rows:
        shape = tuple(row["shape"])
        expected = common.rotate(MODES, rep * 5 + SHAPES.index(shape))
        if row["warmups"] != 20 or [r["mode"] for r in row["results"]] != expected:
            raise ValueError(f"Wrong warmup count or mode order for {shape}")
        decision = row["decision"]
        if (decision["reason"] != "measured" or not decision["cache_hit"]
                or min(decision["cpu_ns"], decision["cuda_ns"]) <= 0
                or decision["device"] != ("cuda" if decision["cuda_ns"] < decision["cpu_ns"] else "cpu")):
            raise ValueError(f"Invalid cached device decision for {shape}")
        for key, limit in (("tuning", 8 * 1024 * 1024), ("zero_budget", 0)):
            report = row[key]
            count = report["count"]
            workspace = report["workspace_bytes"][:count]
            times = report["median_ns"][:count]
            if (not 1 <= count <= 4 or len(times) != count or len(workspace) != count
                    or min(workspace) < 0 or max(workspace) > limit
                    or min(times) <= 0 or report["selected"] != times.index(min(times))):
                raise ValueError(f"Invalid {key} report for {shape}")
            if key == "tuning" and row["workspace_bytes"] != workspace[report["selected"]]:
                raise ValueError(f"Wrong selected workspace for {shape}")
        for r in row["results"]:
            mode = r["mode"]
            wall, events = r["samples_ns"], r["events_ns"]
            if (len(wall) != 1000 or len(events) != (0 if mode in ("cpu", "auto") else 1000)
                    or any(type(t) is not int or t <= 0 for t in wall)
                    or any(type(t) is not int or t < 0 for t in events)):
                raise ValueError(f"Invalid wall or event samples for {mode} {shape}")
            if (r["verified_elements"] != shape[0] * shape[2]
                    or r["checksum"] != common.checksum(*shape)):
                raise ValueError(f"Unexpected output for {mode} {shape}")


def summarize(records):
    runs = records["runs"]
    if not runs or len(runs) != records["metadata"]["repeats"]:
        raise ValueError("Missing repetitions")
    for rep, run in enumerate(runs):
        if run["repetition"] != rep + 1:
            raise ValueError("Repetitions out of sequence")
        validate(run["rows"], rep)
        demo = run["demo"]
        if (demo["round"] != rep or demo["replay_first"] != bool(rep % 2)
                or demo["output"] != [7.5, -2.5] or demo["warmups"] != 20):
            raise ValueError("Invalid two-layer replay")
        for key in ("ordinary_ns", "replay_ns", "ordinary_events_ns", "replay_events_ns"):
            if len(demo[key]) != 1000 or min(demo[key]) < 0:
                raise ValueError(f"Invalid two-layer samples for {key}")
    print("Two-layer resident wall and event medians (us)")
    for mode in ("ordinary", "replay"):
        for field in ("_ns", "_events_ns"):
            values = [v for r in runs for v in r["demo"][mode+field]]
            print(mode + field, statistics.median(values) / 1000)
    print("Microseconds per completed call, pooled across processes")
    for shape in SHAPES:
        rows = [row for run in runs for row in run["rows"] if tuple(row["shape"]) == shape]
        print(shape)
        for mode in MODES:
            cases = [r for row in rows for r in row["results"] if r["mode"] == mode]
            for field, label in [("samples_ns", "wall"), ("events_ns", "event")]:
                times = sorted(t for r in cases for t in r[field])
                if not times:
                    continue
                median = statistics.median(times)
                p95, p99 = [times[math.ceil(len(times) * q) - 1] for q in (0.95, 0.99)]
                rate = round(shape[0] * 1e9 / statistics.mean(times)) if sum(times) else 0
                print(f"  {mode:12} {label:5} median {median/1e3:.3f} p95 {p95/1e3:.3f} "
                      f"p99 {p99/1e3:.3f} examples/s {rate:,}")
        # Compare dispatch to the faster of the same two host paths it can choose.
        overhead = []
        relative_rate = []
        for row in rows:
            means = {r["mode"]: statistics.mean(r["samples_ns"]) for r in row["results"]}
            relative_rate.append(100 * means["direct"] / means["tuned"])
            med = {r["mode"]: statistics.median(r["samples_ns"]) for r in row["results"]}
            overhead.append(100 * (med["auto"] / min(med["cpu"], med["host"]) - 1))
        print("  tuned as a share of direct throughput, median of process ratios "
              f"{statistics.median(relative_rate):.2f}%")
        print(f"  auto vs faster CPU/host, median paired change {statistics.median(overhead):+.2f}%, "
              f"within 10% in {sum(p <= 10 for p in overhead)}/{len(overhead)} processes")


def collect(zig, repeats):
    output = common.output
    if output("git", "status", "--porcelain", "--", "src", "build.zig", "build.zig.zon",
              "benchmarks/cuda_collect.py", "benchmarks/tune_collect.py"):
        raise RuntimeError("Commit compiler and harness changes before collecting")
    meta = dict(revision=output("git", "rev-parse", "HEAD"), os=platform.platform(),
                processor=common.cpu_name(), zig=output(zig, "version"), command=["zig", *BUILD],
                repeats=repeats, gpu_snapshot_fields=["utilization_percent", "used_MiB", "temperature_C"])
    if shutil.which("nvidia-smi"):
        meta["gpus"] = output("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                              "--format=csv,noheader").splitlines()
    start = time.perf_counter_ns()
    subprocess.run([zig, *BUILD], cwd=common.ROOT, check=True)
    meta["build_ns"] = time.perf_counter_ns() - start
    exe = common.ROOT / "zig-out/bin" / ("tune-bench.exe" if os.name == "nt" else "tune-bench")
    runs = []
    for rep in range(repeats):
        before = common.gpu_snapshot()
        with subprocess.Popen([exe, str(rep)], cwd=common.ROOT, stdout=subprocess.PIPE) as process:
            data, _ = process.communicate()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args)
            peak = common.peak_bytes(process)
        rows = [json.loads(line) for line in data.splitlines()]
        validate(rows, rep)
        demo = exe.with_name("cuda-demo.exe" if os.name == "nt" else "cuda-demo")
        sequence = json.loads(subprocess.check_output([demo, "--bench", str(rep)], cwd=common.ROOT))
        runs.append(dict(repetition=rep+1, gpu_before=before, process_peak_bytes=peak,
                         rows=rows, demo=sequence))
    return dict(metadata=meta, runs=runs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--zig", default="zig", help="Zig executable")
    parser.add_argument("--repeats", type=int, default=6, help="fresh processes (default 6)")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text(encoding="utf-8")))
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    zig = shutil.which(args.zig)
    if not zig:
        parser.error("Zig executable unavailable, specify --zig")
    result = collect(Path(zig).resolve(), args.repeats)
    args.file.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    summarize(result)


if __name__ == "__main__":
    main()
