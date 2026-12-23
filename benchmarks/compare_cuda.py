"""Run both revisions on the same desktop and alternate fresh processes."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tarfile
import tempfile
import time

import cuda_collect as common


def build(zig, revision, folder, harness=None):
    archive = subprocess.check_output(["git", "archive", revision, "--", "src", "tests",
                                       "README.md", "build.zig", "build.zig.zon"], cwd=common.ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(folder, filter="data")
    if harness is not None:
        # Only the benchmark driver is shared. Keep each compiler and runtime intact.
        (folder / "src/cuda_bench.zig").write_bytes(harness)
    start = time.perf_counter_ns()
    subprocess.run([zig, *common.BUILD], cwd=folder, check=True)
    return time.perf_counter_ns() - start


def collect(zig, baseline, rounds, queue_only=False):
    output = common.output
    revisions = {"current": output("git", "rev-parse", "HEAD"),
                 "baseline": output("git", "rev-parse", "--verify", "--end-of-options", baseline + "^{commit}")}
    meta = dict(revisions=revisions, zig=output(zig, "version"), processor=common.cpu_name(),
                os=common.platform.platform(), rounds=rounds, build=common.BUILD, build_ns={},
                gpu_snapshot_fields=["utilization_percent", "used_MiB", "temperature_C"])
    if shutil.which("nvidia-smi"):
        meta["gpus"] = output("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                              "--format=csv,noheader").splitlines()
    runs = []
    harness = None
    flags = []
    if queue_only:
        flags = ["--queue-only"]
        meta["queue_only"] = True
        meta["shared_harness"] = revisions["current"] + ":src/cuda_bench.zig"
        harness = subprocess.check_output(["git", "show", meta["shared_harness"]], cwd=common.ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        for name, rev in revisions.items():
            meta["build_ns"][name] = build(zig, rev, Path(tmp) / name, harness)
        for rep in range(rounds):
            for name in (list(revisions) if rep % 2 == 0 else list(revisions)[::-1]):
                exe = Path(tmp) / name / "zig-out/bin" / ("cuda-bench.exe" if os.name == "nt" else "cuda-bench")
                load = common.gpu_snapshot()
                with subprocess.Popen([exe, str(rep), *flags], cwd=exe.parent, stdout=subprocess.PIPE) as proc:
                    data, _ = proc.communicate()
                    if proc.returncode:
                        raise subprocess.CalledProcessError(proc.returncode, proc.args)
                    peak = common.peak_bytes(proc)
                rows = [json.loads(line) for line in data.splitlines()]
                common.validate(rows, rep, queue_only=queue_only)
                runs.append(dict(revision=name, repetition=rep+1, gpu_before=load, process_peak_bytes=peak, rows=rows))
    return dict(metadata=meta, runs=runs)


def summarize(data):
    grouped = {}
    queue_only = data["metadata"].get("queue_only", False)
    for run in data["runs"]:
        common.validate(run["rows"], run["repetition"] - 1, queue_only=queue_only)
        grouped.setdefault(run["revision"], []).append(run)
    if set(grouped) != {"current", "baseline"}:
        raise ValueError("Expected current and baseline runs")
    for name, runs in grouped.items():
        if [r["repetition"] for r in runs] != list(range(1, data["metadata"]["rounds"]+1)):
            raise ValueError("Missing rounds")
        print(name)
        common.summarize(runs, queue_only=queue_only)
    for shape in common.SHAPES:
        for mode in (["queued"] if queue_only else common.MODES):
            samples = {
                name: [r["samples_ns"] for run in runs for row in run["rows"]
                       if tuple(row["shape"]) == shape for r in row["results"] if r["mode"] == mode]
                for name, runs in grouped.items()
            }
            for label, statistic in (("median", median), ("p95", p95)):
                ratios = [100 * (statistic(a) / statistic(b) - 1)
                          for a, b in zip(samples["current"], samples["baseline"], strict=True)]
                print(shape, mode, label, f"paired change {median(ratios):+.2f}%, "
                      f"lower in {sum(x < 0 for x in ratios)}/{len(ratios)}")


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--baseline", default="2af1107", help="trusted Git revision to build")
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--queue-only", action="store_true",
                        help="Use the current Zig driver on both revisions for 1,000 groups of 50 calls")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text()))
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    zig = shutil.which(args.zig)
    if not zig:
        parser.error("Zig executable not found")
    data = collect(Path(zig).resolve(), args.baseline, args.rounds, args.queue_only)
    summarize(data)
    args.file.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
