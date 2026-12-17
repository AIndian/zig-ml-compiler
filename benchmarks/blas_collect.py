"""Compare Zig and one-thread OpenBLAS from a clean Git export on Linux."""
import argparse
import functools
import hashlib
import io
import json
import math
import os
import platform
import statistics
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ["zig", "build", "blas-bench-bin", "-Doptimize=fast"]
SHAPES = [(16, 128, 128), (128, 128, 128), (1024, 128, 128), (256, 512, 512)]


@functools.cache
def checksum(m, k, n):
    # Collapse the modular input/parameter sequences into one period. Zig
    # checks both full arrays, and this independently checks the emitted sum.
    total = 0
    for r in range(min(m, 31)):
        for c in range(min(n, 17)):
            dot = sum(((r*k+p) % 31-15) * ((p*n+c) % 17-8) for p in range(k))
            total += (max(0, dot + 16*((k*n+c) % 17-8))
                      * len(range(r, m, 31)) * len(range(c, n, 17)))
    return total / 1024


def validate(rows, rep, meta):
    i = rep % len(SHAPES)
    if [tuple(row["shape"]) for row in rows] != SHAPES[i:] + SHAPES[:i]:
        raise ValueError("Missing or out-of-order shapes")
    for row in rows:
        shape = tuple(row["shape"])
        order = ["zig", "openblas"]
        if (rep + SHAPES.index(shape)) % 2:
            order.reverse()
        if (row["order"] != order or row["zig"] != meta["zig"]
                or row["openblas_config"] != meta["openblas_config"]
                or (row["threads"], row["precision"], row["optimize"], row["warmups"])
                != (1, "f32", "fast", 20)):
            raise ValueError(f"Invalid configuration for {shape}")
        if row["verified_elements"] != shape[0]*shape[2] or row["checksum"] != checksum(*shape):
            raise ValueError(f"Invalid output for {shape}")
        for backend in order:
            samples = row[backend + "_ns"]
            if len(samples) != 1000 or any(type(t) is not int or t <= 0 for t in samples):
                raise ValueError(f"Invalid {backend} timings for {shape}")


def summarize(data):
    meta, runs = data["metadata"], data["runs"]
    if len(runs) != meta["repeats"] or not runs:
        raise ValueError("Missing benchmark processes")
    for rep, run in enumerate(runs):
        if run["repetition"] != rep + 1:
            raise ValueError("Unexpected repetition number")
        validate(run["rows"], rep, meta)
    print(meta["openblas_config"], "logical CPU", meta["logical_cpu"])
    for shape in SHAPES:
        cases = [r for run in runs for r in run["rows"] if tuple(r["shape"]) == shape]
        for backend in ("zig", "openblas"):
            times = sorted(t for row in cases for t in row[backend + "_ns"])
            p95, p99 = [times[math.ceil(len(times)*q)-1] for q in (.95, .99)]
            print(shape, backend, "median/p95/p99 ns", statistics.median(times),
                  p95, p99, "examples/s", round(shape[0]*1e9/statistics.mean(times)))
        changes = [100 * (statistics.median(r["zig_ns"]) / statistics.median(r["openblas_ns"]) - 1)
                   for r in cases]
        print(f"  Zig vs OpenBLAS paired median {statistics.median(changes):+.2f}%, "
              f"lower in {sum(x < 0 for x in changes)}/{len(changes)} rounds")


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--cpu", type=int, help="logical CPU to pin measurements to")
    parser.add_argument("--repeats", type=int, default=8, help="fresh processes (default 8)")
    parser.add_argument("--library", type=Path, help="path to the LP64 OpenBLAS shared library")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text()))
    if not args.library or not args.library.is_file():
        parser.error("--library must point to an existing LP64 OpenBLAS shared library")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    available = os.sched_getaffinity(0)
    cpu = min(available) if args.cpu is None else args.cpu
    if cpu not in available:
        parser.error("--cpu must be an available logical CPU")
    if output("git", "status", "--porcelain", "--", "src", "tests", "build.zig", "build.zig.zon",
              "benchmarks/blas_collect.py"):
        raise RuntimeError("Commit the compiler and benchmark changes before collecting")
    revision = output("git", "rev-parse", "HEAD")
    library = args.library.resolve()
    with library.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    meta = dict(revision=revision, os=platform.platform(), logical_cpu=cpu, zig=output("zig", "version"),
                processor=next(line.split(":", 1)[1].strip() for line in
                               Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                library=library.name, library_sha256=digest, repeats=args.repeats, command=BUILD)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(["git", "archive", revision, "--", "src", "tests",
                                          "build.zig", "build.zig.zon", "README.md"], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(tmp, filter="data")
        start = time.perf_counter_ns()
        subprocess.run(BUILD, cwd=tmp, check=True)
        meta["build_ns"] = time.perf_counter_ns() - start
        os.sched_setaffinity(0, {cpu})
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for rep in range(args.repeats):
            raw = subprocess.check_output(["./zig-out/bin/blas-bench", library, str(rep)], cwd=tmp, env=env)
            rows = [json.loads(line) for line in raw.splitlines()]
            if rep == 0 and rows:
                meta["openblas_config"] = rows[0]["openblas_config"]
            validate(rows, rep, meta)
            runs.append(dict(repetition=rep+1, rows=rows))
    data = dict(metadata=meta, runs=runs)
    summarize(data)
    args.file.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
