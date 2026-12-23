"""Build and run the CPU/CUDA benchmark. All timing loops are in Zig."""
import argparse
import functools
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(16, 128, 128), (128, 128, 128), (1024, 128, 128), (256, 512, 512)]
MODES = ["cpu", "resident", "host_to_host", "queued"]
BUILD = ["build", "cuda-bench-bin", "-Dcuda=true", "-Doptimize=fast"]


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def cpu_name():
    if os.name == "nt":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as processor:
            return winreg.QueryValueEx(processor, "ProcessorNameString")[0].strip()
    return next(line.split(":", 1)[1].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))


def peak_bytes(process):
    """Read the Windows process high-water mark before releasing its handle."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                    ("peak_working_set", ctypes.c_size_t), ("unused", ctypes.c_size_t * 7)]

    counters = ProcessMemoryCounters()
    query = ctypes.WinDLL("kernel32", use_last_error=True).K32GetProcessMemoryInfo
    if not query(wintypes.HANDLE(process._handle), ctypes.byref(counters), ctypes.sizeof(counters)):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak_working_set


@functools.cache
def checksum(m, k, n):
    # The executable checks each element before emitting a row. Also verify
    # its checksum independently from the input and weight sequences.
    total = 0
    for r in range(min(m, 31)):
        for c in range(min(n, 17)):
            dot = sum(((r*k+p) % 31-15) * ((p*n+c) % 17-8) for p in range(k))
            value = max(0, dot + 16*((k*n+c) % 17-8))
            total += value * len(range(r, m, 31)) * len(range(c, n, 17))
    return total / 1024


def rotate(items, offset):
    i = offset % len(items)
    return items[i:] + items[:i]


def validate(rows, rep, *, queue_only=False):
    if [tuple(row["shape"]) for row in rows] != rotate(SHAPES, rep):
        raise ValueError("Missing or out-of-order shapes")
    for row in rows:
        shape = tuple(row["shape"])
        modes = ["queued"] if queue_only else rotate(MODES, rep + SHAPES.index(shape))
        if [r["mode"] for r in row["results"]] != modes:
            raise ValueError("Missing or out-of-order measurements")
        if (row["threads"], row["warmups"], row["optimize"], row["precision"],
                row["host_memory"], row["seed"]) != (1, 20, "fast", "f32", "pageable", 0):
            raise ValueError("Unexpected benchmark configuration")
        m, k, n = shape
        buffers = 4 * m * (k + n)
        if (row["weights_bytes"] != 4 * (k*n + n)
                or row["request_bytes"] != buffers + row["workspace_bytes"]
                or row["host_tensor_bytes"] != buffers + row["weights_bytes"]):
            raise ValueError(f"Unexpected buffer sizes for {shape}")
        for result in row["results"]:
            mode = result["mode"]
            group = 50 if mode == "queued" else 1
            wall, events = result["samples_ns"], result["events_ns"]
            expected = 1000 if queue_only else 1000 // group
            if (result["calls_per_sample"] != group or len(wall) != expected or min(wall) <= 0
                    or len(events) != (0 if mode == "cpu" else len(wall)) or min(events, default=0) < 0):
                raise ValueError(f"Invalid {mode} samples for {shape}")
            if (result["verified_elements"] != shape[0]*shape[2]
                    or result["checksum"] != checksum(*shape)):
                raise ValueError(f"Invalid {mode} output for {shape}")


def summarize(runs, *, queue_only=False):
    print("Times in us per call. Queued observations are averages over 50 calls.")
    for shape in SHAPES:
        rows = [row for run in runs for row in run["rows"] if tuple(row["shape"]) == shape]
        print(shape, "device bytes", max(r["weights_bytes"] + r["request_bytes"] for r in rows))
        for mode in (["queued"] if queue_only else MODES):
            cases = [r for row in rows for r in row["results"] if r["mode"] == mode]
            for field in ("samples_ns", "events_ns"):
                values = sorted(t / r["calls_per_sample"] for r in cases for t in r[field])
                if not values:
                    continue
                med = statistics.median(values)
                p95, p99 = [values[math.ceil(len(values)*q)-1] for q in (.95, .99)]
                rate = round(shape[0]*1e9/statistics.mean(values))
                label = "wall" if field == "samples_ns" else "event"
                print(f"  {mode:12} {label:5} median {med/1e3:.3f} p95 {p95/1e3:.3f} "
                      f"p99 {p99/1e3:.3f} examples/s {rate:,}")


def gpu_snapshot():
    """Sample between processes, outside timed work. Includes other GPU users."""
    if not shutil.which("nvidia-smi"):
        return None
    return output("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                  "--format=csv,noheader,nounits").splitlines()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--zig", default="zig", help="Zig executable")
    parser.add_argument("--repeats", type=int, default=5, help="number of fresh processes")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        records = json.loads(args.file.read_text())
        if len(records["runs"]) != records["metadata"]["repeats"]:
            raise ValueError("Missing benchmark repetitions")
        for rep, run in enumerate(records["runs"]):
            validate(run["rows"], rep)
        return summarize(records["runs"])
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if output("git", "status", "--porcelain", "--", "src", "build.zig", "build.zig.zon",
              "benchmarks/cuda_collect.py"):
        raise RuntimeError("Commit compiler and harness changes before collecting")
    zig = shutil.which(args.zig)
    if not zig:
        parser.error("Zig executable unavailable, specify --zig")
    zig = Path(zig).resolve()
    meta = dict(revision=output("git", "rev-parse", "HEAD"), os=platform.platform(),
                processor=cpu_name(), zig=output(zig, "version"), command=["zig", *BUILD],
                repeats=args.repeats)
    if shutil.which("nvidia-smi"):
        meta["gpus"] = output("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                              "--format=csv,noheader").splitlines()
    start = time.perf_counter_ns()
    subprocess.run([zig, *BUILD], cwd=ROOT, check=True)
    meta["build_ns"] = time.perf_counter_ns() - start
    executable = ROOT / "zig-out/bin" / ("cuda-bench.exe" if os.name == "nt" else "cuda-bench")
    runs = []
    meta["gpu_snapshot_fields"] = ["utilization_percent", "used_MiB", "temperature_C"]
    for rep in range(args.repeats):
        before = gpu_snapshot()
        with subprocess.Popen([executable, str(rep)], cwd=ROOT, stdout=subprocess.PIPE) as process:
            data, _ = process.communicate()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args)
            peak = peak_bytes(process)
        rows = [json.loads(line) for line in data.splitlines()]
        validate(rows, rep)
        runs.append(dict(repetition=rep+1, gpu_before=before, process_peak_bytes=peak, rows=rows))
    args.file.write_text(json.dumps(dict(metadata=meta, runs=runs), separators=(",", ":")) + "\n")
    summarize(runs)


if __name__ == "__main__":
    main()
