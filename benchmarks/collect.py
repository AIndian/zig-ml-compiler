"""Linux measurement driver. All inference and timing loops live in Zig or OxCaml."""
import argparse
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIG = ["zig", "build", "bench-bin", "-Doptimize=fast"]
OX = ["ocamlopt", "-O3", "-extension-universe", "beta", "-favx", "-favx2",
      "-I", "+stdlib_stable", "stdlib_stable.cmxa", "clock.c", "ox_dense.ml",
      "-o", "ox-bench"]


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def reference(m, k, n):
    # Products are exact multiples of 1/1024. Use integer math throughout.
    return [max(0, sum(((r*k+p) % 31-15) * ((p*n+c) % 17-8) for p in range(k))
                + 16*((k*n+c) % 17-8)) / 1024
            for r in range(m) for c in range(n)]


def run(command, expected):
    # GNU time forks a separate child, keeping Python's resident set out of the peak.
    with tempfile.NamedTemporaryFile() as peak:
        data = subprocess.check_output(["time", "-f", "%M", "-o", peak.name, *command])
        rss_bytes = int(peak.read()) * 1024
        rows = [json.loads(line) for line in data.splitlines()]
    if [r["shape"] for r in rows] != [list(s) for s in expected]:
        raise ValueError("Missing or out-of-order shapes")
    for row in rows:
        shape = tuple(row["shape"])
        actual = row.pop("output")
        # Zig emits the shortest round-trip f32 decimals. Compare in f32.
        packed = struct.Struct(f"<{len(actual)}f")
        if packed.pack(*actual) != packed.pack(*expected[shape]):
            raise ValueError(f"Output mismatch for {shape}")
        samples = row["samples_ns"]
        if len(samples) != 1000 or min(samples) < 0 or row["warmups"] != 20:
            raise ValueError("Invalid timing samples")
        row["checksum"] = sum(expected[shape])
        row["verified_elements"] = len(actual)
        row["process_peak_rss_bytes"] = rss_bytes
    return rows


def summarize(records):
    for backend in dict.fromkeys(row["backend"] for row in records):
        rows = [r for r in records if r["backend"] == backend]
        for shape in dict.fromkeys(tuple(r["shape"]) for r in rows):
            cases = [r for r in rows if tuple(r["shape"]) == shape]
            samples = sorted(t for r in cases for t in r["samples_ns"])
            p95, p99 = [samples[math.ceil(len(samples)*p)-1] for p in (.95, .99)]
            print(backend, shape, "median/p95/p99 ns", statistics.median(samples),
                  p95, p99, "examples/s", round(shape[0]*1e9/statistics.mean(samples)))
            if cases[0].get("groups_ns"):
                print("  median group ns/call", statistics.median(
                    t/r["group_size"] for r in cases for t in r["groups_ns"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--oxcaml", action="store_true", help="also run OxCaml and 8-lane Zig")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text())["runs"])
    if output("git", "status", "--porcelain", "--", "src", "build.zig", "build.zig.zon",
              "benchmarks/*.py", "benchmarks/*.ml", "benchmarks/*.c"):
        raise RuntimeError("Commit harness and compiler changes before collecting")
    meta = dict(revision=output("git", "rev-parse", "HEAD"), os=platform.platform(),
                processor=next(line.split(":")[1].strip() for line in
                               Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")),
                logical_cpu=args.cpu, zig=output("zig", "version"), builds={})
    shapes = [(16, 128, 128), (3, 5, 7), (17, 127, 131)]
    expected = {shape: reference(*shape) for shape in shapes}
    commands = {"zig-native": ZIG}
    if args.oxcaml:
        meta["ocamlopt"] = output("ocamlopt", "-version")
        if "flambda2: true" not in output("ocamlopt", "-config"):
            raise RuntimeError("Use the OxCaml compiler with Flambda 2")
        if "avx2" not in Path("/proc/cpuinfo").read_text():
            raise RuntimeError("OxCaml fixture requires AVX2")
        commands.update({"zig-v3": ZIG + ["-Dcpu=x86_64_v3"], "oxcaml": OX})
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        builds = {}
        for name, cmd in commands.items():
            directory = Path(tmp) / name
            directory.mkdir()
            if name == "oxcaml":
                for file in ("clock.c", "ox_dense.ml"):
                    shutil.copy(ROOT / "benchmarks" / file, directory)
                builds[name] = [str(directory / "ox-bench")]
            else:
                for file in ("build.zig", "build.zig.zon", "README.md"):
                    shutil.copy(ROOT / file, directory)
                for tree in ("src", "tests"):
                    shutil.copytree(ROOT / tree, directory / tree)
                builds[name] = [str(directory / "zig-out/bin/ml-bench"), "--samples"]
            start = time.perf_counter_ns()
            subprocess.run(cmd, cwd=directory, check=True)
            meta["builds"][name] = {"command": cmd, "wall_ns": time.perf_counter_ns()-start}
        os.sched_setaffinity(0, {args.cpu})
        for rep in range(5):
            names = list(commands)
            shift = rep % len(names)
            for name in names[shift:] + names[:shift]:
                check = {shapes[0]: expected[shapes[0]]} if name == "oxcaml" else expected
                for row in run(builds[name], check):
                    runs.append(dict(backend=name, repetition=rep+1, **row))
    args.file.write_text(json.dumps(dict(metadata=meta, runs=runs), separators=(",", ":")) + "\n")
    summarize(runs)


if __name__ == "__main__":
    main()
