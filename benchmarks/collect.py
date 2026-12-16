"""Linux measurement driver. All inference and timing loops live in Zig or OxCaml."""
import argparse
import io
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIG = ["zig", "build", "bench-bin", "-Doptimize=fast"]
RESIDUAL = ["zig", "build", "graph-bench-bin", "-Doptimize=fast"]
OX = ["ocamlopt", "-O3", "-extension-universe", "beta", "-favx", "-favx2",
      "-I", "+stdlib_stable", "stdlib_stable.cmxa", "clock.c", "ox_dense.ml",
      "-o", "ox-bench"]


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build(directory, revision, cmd):
    # Use the same clean export for both Zig versions. Never switch the checkout.
    if cmd == OX:
        source, paths = revision + ":benchmarks", ["clock.c", "ox_dense.ml"]
        executable = [str(directory / "ox-bench")]
    else:
        source, paths = revision, ["build.zig", "build.zig.zon", "README.md", "src", "tests"]
        if cmd == RESIDUAL:
            executable = [str(directory / "zig-out/bin/graph-bench")]
        else:
            executable = [str(directory / "zig-out/bin/ml-bench"), "--samples"]
    archive = subprocess.check_output(["git", "archive", source, "--", *paths], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(directory, filter="data")
    start = time.perf_counter_ns()
    subprocess.run(cmd, cwd=directory, check=True)
    return executable, dict(revision=revision, command=cmd, wall_ns=time.perf_counter_ns()-start)


def order(names, rep):
    # Each executable visits every slot once per cycle. Mirror the next cycle
    # so each pair runs in both orders equally over two full cycles.
    cycle, shift = divmod(rep, len(names))
    rotated = names[shift:] + names[:shift]
    return rotated[::-1] if cycle % 2 else rotated


def reference(m, k, n):
    # Products are exact multiples of 1/1024. Use integer math throughout.
    return [max(0, sum(((r*k+p) % 31-15) * ((p*n+c) % 17-8) for p in range(k))
                + 16*((k*n+c) % 17-8)) / 1024
            for r in range(m) for c in range(n)]


def process_stats(row):
    samples = sorted(row["samples_ns"])
    stats = {"median_ns": statistics.median(samples), "p95_ns": samples[math.ceil(len(samples)*.95)-1]}
    if row.get("groups_ns"):
        stats["group_median_ns"] = statistics.median(row["groups_ns"]) / row["group_size"]
    return stats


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
        if (row["threads"], row["placement"], row["precision"], row["seed"]) != (1, "host", "f32", 0):
            raise ValueError("Mismatched benchmark configuration")
        if shape == (3, 5, 7) and (len(row["groups_ns"]) != 100 or row["group_size"] != 128):
            raise ValueError("Missing grouped timings")
        row.update(process_stats(row))
        row["checksum"] = sum(expected[shape])
        row["verified_elements"] = len(actual)
        row["process_peak_rss_bytes"] = rss_bytes
    return rows


def paired(records):
    # Compare processes from the same round and shape. Do not pair individual
    # calls across processes or treat them as independent trials.
    by_backend = {}
    for row in records:
        cases = by_backend.setdefault(row["backend"], {})
        case = (tuple(row["shape"]), row["repetition"])
        if case in cases:
            raise ValueError(f"Duplicate sample set for {case}")
        cases[case] = process_stats(row)
    for variant in ("native", "v3"):
        current = "zig-" + variant
        if current not in by_backend:
            continue
        for other in ("baseline-" + variant, "oxcaml"):
            if other not in by_backend:
                continue
            comparisons = {}
            for key, base in by_backend[other].items():
                subject = by_backend[current][key]
                for metric, value in base.items():
                    if value > 0:
                        changes = comparisons.setdefault((key[0], metric), [])
                        changes.append(100 * (subject[metric] / value - 1))
            for (shape, metric), changes in comparisons.items():
                print(f"  {current} vs {other} {shape} {metric}: "
                      f"paired median {statistics.median(changes):+.2f}% "
                      f"[{min(changes):+.2f}%, {max(changes):+.2f}%], "
                      f"lower in {sum(d < 0 for d in changes)}/{len(changes)} rounds")


def collect_residual(args, meta):
    variants = ["static_optimized", "static_unoptimized", "runtime_optimized"]
    expected = reference(16, 128, 128)
    checksum = sum(v + (i % 31 - 15) / 16 for i, v in enumerate(expected))
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        cmd, meta["builds"]["residual"] = build(Path(tmp), meta["revision"], RESIDUAL)
        os.sched_setaffinity(0, {args.cpu})
        for rep in range(args.repeats):
            data = subprocess.check_output([*cmd, str(rep)])
            rows = [json.loads(line) for line in data.splitlines()]
            shift = rep % len(variants)
            names = [r["name"] for r in rows]
            if names != variants[shift:] + variants[:shift]:
                raise ValueError("Unexpected residual benchmark order")
            meta["process_order"].append(names)
            for row in rows:
                if (row["verified_elements"] != len(expected) or row["checksum"] != checksum
                        or row["shape"] != [16, 128, 128] or row["warmups"] != 20
                        or len(row["samples_ns"]) != 1000 or min(row["samples_ns"]) < 0):
                    raise ValueError("Invalid residual measurement")
                row.update(process_stats(row))
                runs.append(dict(backend=row.pop("name"), repetition=rep+1, **row))
    meta.update(threads=1, precision="f32", placement="host", seed=0)
    args.file.write_text(json.dumps(dict(metadata=meta, runs=runs), separators=(",", ":")) + "\n")
    summarize(runs)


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
    if any(r["backend"].startswith("baseline-") for r in records):
        paired(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--oxcaml", action="store_true", help="also run OxCaml and 8-lane Zig")
    parser.add_argument("--baseline", help="also build a trusted Git revision for native and x86-64-v3 Zig")
    parser.add_argument("--residual", action="store_true", help="measure the three current residual paths only")
    parser.add_argument("--repeats", type=int, default=5, help="fresh processes per executable (default: 5)")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize(json.loads(args.file.read_text())["runs"])
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    available = os.sched_getaffinity(0)
    if args.cpu is None:
        args.cpu = min(available)
    if args.cpu not in available:
        parser.error("--cpu must be an available logical CPU")
    if output("git", "status", "--porcelain", "--", "src", "tests", "build.zig", "build.zig.zon",
              "benchmarks/*.py", "benchmarks/*.ml", "benchmarks/*.c"):
        raise RuntimeError("Commit harness and compiler changes before collecting")
    meta = dict(revision=output("git", "rev-parse", "HEAD"), os=platform.platform(),
                processor=next(line.split(":")[1].strip() for line in
                               Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")),
                logical_cpu=args.cpu, zig=output("zig", "version"), builds={},
                repeats=args.repeats, process_order=[])
    if args.residual:
        if args.baseline or args.oxcaml:
            parser.error("The residual test has no v0.1 or OxCaml counterpart")
        return collect_residual(args, meta)
    shapes = [(16, 128, 128), (3, 5, 7), (17, 127, 131)]
    expected = {shape: reference(*shape) for shape in shapes}
    revision = meta["revision"]
    v3 = ZIG + ["-Dcpu=x86_64_v3"]
    commands = {"zig-native": (revision, ZIG)}
    if args.oxcaml or args.baseline:
        if "avx2" not in Path("/proc/cpuinfo").read_text():
            raise RuntimeError("Comparison builds require an x86-64-v3 CPU with AVX2")
        commands["zig-v3"] = (revision, v3)
    if args.oxcaml:
        meta["ocamlopt"] = output("ocamlopt", "-version")
        if "flambda2: true" not in output("ocamlopt", "-config"):
            raise RuntimeError("Use the OxCaml compiler with Flambda 2")
        commands["oxcaml"] = (revision, OX)
    if args.baseline:
        baseline = output("git", "rev-parse", "--verify", "--end-of-options",
                          args.baseline + "^{commit}")
        meta["baseline"] = baseline
        commands["baseline-native"] = (baseline, ZIG)
        commands["baseline-v3"] = (baseline, v3)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        builds = {}
        for name, (source, cmd) in commands.items():
            directory = Path(tmp) / name
            directory.mkdir()
            builds[name], meta["builds"][name] = build(directory, source, cmd)
        os.sched_setaffinity(0, {args.cpu})
        for rep in range(args.repeats):
            sequence = order(list(commands), rep)
            meta["process_order"].append(sequence)
            for name in sequence:
                check = {shapes[0]: expected[shapes[0]]} if name == "oxcaml" else expected
                for row in run(builds[name], check):
                    if (name.endswith("-v3") or name == "oxcaml") and row["lanes"] != 8:
                        raise ValueError(f"Expected 8 lanes for {name}")
                    runs.append(dict(backend=name, repetition=rep+1, **row))
    args.file.write_text(json.dumps(dict(metadata=meta, runs=runs), separators=(",", ":")) + "\n")
    summarize(runs)


if __name__ == "__main__":
    main()
