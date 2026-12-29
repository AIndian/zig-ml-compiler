"""Run a Zig stress worker, persist its evidence, and reject incomplete runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400
LIMIT = 128 << 20
RSS_LIMIT = 1024 << 20
RSS_GROWTH = 64 << 20
SHAPES = [(3, 5, 7, False), (17, 127, 131, False), (16, 128, 128, True),
          (256, 128, 128, True), (64, 512, 512, False)]
DENSE128 = [(m, 128, 128, False) for m in (1, 16, 64)]
RESIDUAL128 = (16, 128, 128, True)
AUTO_CASES = [(1, 512, 512), (64, 128, 128)]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def peak_bytes(child):
    if os.name == "nt":
        sys.path.insert(0, str(ROOT / "benchmarks"))
        try:
            from cuda_collect import peak_bytes as query
        finally:
            sys.path.pop(0)
        return query(child)
    if sys.platform.startswith("linux"):
        try:
            for line in Path(f"/proc/{child.pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except (FileNotFoundError, ProcessLookupError):
            return None
    return None


def check_setup(record, duration, interval, replay, dense128, residual128, auto_cpu=False):
    require(record["event"] == "ready" and record["seconds"] == duration
            and record["interval"] == interval, "worker configuration mismatch")
    shapes = SHAPES + DENSE128 if dense128 else SHAPES
    require([(s["m"], s["k"], s["n"], s["residual"]) for s in record["shapes"]] == shapes,
            "unexpected model set")
    require(not residual128 or dense128, "residual128 requires dense128")
    packed = DENSE128 + [RESIDUAL128] if residual128 else DENSE128
    for key, enabled, cases in (("dense128", dense128, packed),
                                ("residual128", residual128, [RESIDUAL128])):
        if enabled:
            flags = record.get(key)
            require(replay and isinstance(flags, list) and all(type(v) is bool for v in flags)
                    and flags == [case in cases for case in shapes], f"missing {key} coverage")
        else:
            require(key not in record, f"unexpected {key} metadata")
    if auto_cpu:
        cases = record.get("auto_cases")
        require(residual128 and isinstance(cases, list) and len(cases) == len(AUTO_CASES),
                "missing auto CPU coverage")
        for case, shape in zip(cases, AUTO_CASES):
            require(isinstance(case, dict) and all(type(case.get(k)) is int for k in ("m", "k", "n"))
                    and (case["m"], case["k"], case["n"]) == shape, "unexpected auto CPU model")
            decision = case.get("decision")
            require(isinstance(decision, dict) and decision.get("device") == "cpu"
                    and decision.get("reason") == "measured" and decision.get("cache_hit") is False
                    and decision.get("pinned_bytes") == 0
                    and all(type(decision.get(k)) is int for k in ("cpu_ns", "cuda_ns"))
                    and 0 < decision["cpu_ns"] <= decision["cuda_ns"], "expected measured CPU dispatch")
            compact = decision.get("cpu_compact")
            require(type(compact) is bool and type(decision.get("cpu_packed_bytes")) is int
                    and decision["cpu_packed_bytes"] == shape[1] * shape[2] * (2 if compact else 4),
                    "incorrect auto CPU panel size")
    else:
        require("auto_cases" not in record, "unexpected auto CPU metadata")
    require((record["cpu_per_round"], record["cuda_per_round"], record["warmups"],
             record["selection"], record["precision"]) == (1, 2, 20, "explicit", "fp32"),
            "incorrect workload")
    if replay:
        require(type(record.get("replay_per_round")) is int and record["replay_per_round"] == 1,
                "unexpected CUDA replay policy")
    else:
        require("replay_per_round" not in record, "unexpected CUDA replay policy")
    require(record["limit_per_backend"] == LIMIT and 0 < record["host_bytes"] <= LIMIT
            and 0 < record["device_bytes"] <= LIMIT, "explicit memory limit exceeded")
    require(0 < record["peak_rss"] <= RSS_LIMIT, "invalid process high-water mark")


def check_progress(row, ready, previous):
    require(row["event"] == "progress", "unexpected worker event")
    require(row["host_bytes"] == ready["host_bytes"] and row["device_bytes"] == ready["device_bytes"],
            "explicit memory changed after warmup")
    require(previous.get("peak_rss", ready["peak_rss"]) <= row["peak_rss"] <= min(RSS_LIMIT, ready["peak_rss"] + RSS_GROWTH),
            "process memory budget exceeded")
    require(row["rounds"] > previous["rounds"] and row["elapsed_ns"] > previous["elapsed_ns"],
            "worker stopped making progress")
    require(row["elapsed_ns"] - previous["elapsed_ns"] <= (ready["interval"] + 30) * 10**9,
            "missing interval")
    elements = 0
    for i, (entry, shape) in enumerate(zip(row["totals"], ready["shapes"], strict=True)):
        m, n = shape["m"], shape["n"]
        require(entry["rounds"] * len(ready["shapes"]) == row["rounds"], "unbalanced shapes")
        if ready.get("replay_per_round") == 1:
            require(type(entry.get("replays")) is int and entry["replays"] == entry["rounds"],
                    "expected one CUDA replay per round")
        else:
            require("replays" not in entry, "missing CUDA replay policy")
        require(entry["checked"] == entry["rounds"] * m * n * 3, "wrong output count")
        elements += entry["checked"]
        for field in ("cpu_ns", "cuda_event_ns", "concurrent_wall_ns"):
            require(entry[field] >= (previous["totals"][i][field] if "totals" in previous else 0),
                    "nonmonotonic timings")
    require(elements == row["checked"], "unverified outputs")
    if "auto_cases" in ready:
        cycles = row["rounds"] // len(ready["shapes"])
        require(type(row.get("auto_cpu_requests")) is int
                and row["auto_cpu_requests"] == cycles * len(AUTO_CASES)
                and type(row.get("auto_checked")) is int
                and row["auto_checked"] == cycles * sum(m*n for m, _, n in AUTO_CASES),
                "wrong auto CPU counts")
    else:
        require("auto_cpu_requests" not in row and "auto_checked" not in row, "unexpected auto CPU counts")


def check_exit(end, last, seconds):
    require(end["event"] == "complete" and end["error_name"] is None, "worker did not complete")
    require(end["elapsed_ns"] >= seconds * 10**9 and all(end[k] == last[k]
            for k in ("elapsed_ns", "rounds", "checked")), "incomplete duration or counts")
    for key in ("auto_cpu_requests", "auto_checked"):
        if key in last:
            require(type(end.get(key)) is int and end[key] == last[key], "incomplete auto CPU counts")
        else:
            require(key not in end, "unexpected auto CPU counts")
    require(end["host_outstanding_bytes"] == end["device_outstanding_bytes"] == end["fallbacks"] == 0,
            "leak or fallback")
    require(end["device_allocations"] > 0 and end["pinned_allocations"] > 0, "missing allocation accounting")


def verify(path, require_day=False):
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    require(len(records) >= 5, "incomplete evidence")
    meta, ready, *updates, end, status = records
    seconds = meta["seconds"]
    require(meta["event"] == "start" and 1 <= seconds <= DAY and 1 <= meta["interval"] <= min(300, seconds),
            "invalid run metadata")
    require(not require_day or seconds == DAY, "a full day is required")
    # Original stress records used two ordinary streams.
    replay = meta.get("replay", False)
    require(type(replay) is bool, "invalid replay metadata")
    dense128 = meta.get("dense128", False)
    require(type(dense128) is bool, "invalid dense128 metadata")
    residual128 = meta.get("residual128", False)
    require(type(residual128) is bool, "invalid residual128 metadata")
    require("auto_cpu" not in meta or meta["auto_cpu"] is True, "invalid auto CPU metadata")
    check_setup(ready, seconds, meta["interval"], replay, dense128, residual128, meta.get("auto_cpu", False))
    require(len(updates) == (seconds + meta["interval"] - 1) // meta["interval"],
            "wrong checkpoint count")
    prev = {"elapsed_ns": 0, "rounds": 0}
    for index, row in enumerate(updates, 1):
        due = min(seconds, index * meta["interval"]) * 10**9
        require(due <= row["elapsed_ns"] <= due + 30 * 10**9, "checkpoint off schedule")
        check_progress(row, ready, prev)
        prev = row
    check_exit(end, prev, seconds)
    require(status["worker_sha256"] == meta["worker_sha256"], "worker binary changed")
    require(status["event"] == "exit" and status["code"] == 0
            and status["duration_ns"] >= seconds * 10**9, "worker exited early or failed")
    require(prev["peak_rss"] <= end["peak_rss"] <= status["peak_rss"] <= min(RSS_LIMIT, ready["peak_rss"] + RSS_GROWTH),
            "peak RSS too high")

    def packed_requests(key):
        return sum(t["rounds"] * 2 for t, flag in zip(prev["totals"], ready.get(key, [])) if flag)

    return dict(revision=meta["revision"], passed=True, full_day=seconds == DAY,
                seconds=round(end["elapsed_ns"] / 1e9, 4), checkpoints=len(updates),
                cpu_requests=end["rounds"], gpu_requests=end["rounds"] * 2,
                auto_cpu_requests=end.get("auto_cpu_requests", 0), auto_checked=end.get("auto_checked", 0),
                replay_requests=end["rounds"] if replay else 0,
                dense128_requests=packed_requests("dense128"),
                residual128_requests=packed_requests("residual128"),
                checked=end["checked"], host_bytes=ready["host_bytes"],
                device_bytes=ready["device_bytes"], peak_rss=status["peak_rss"],
                warmed_rss_growth=status["peak_rss"] - ready["peak_rss"])


def run(args):
    worker = args.worker.resolve(strict=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "build.zig",
                                "build.zig.zon", "scripts/soak.py", "benchmarks/cuda_collect.py"], cwd=ROOT):
        raise RuntimeError("Commit the worker sources before collecting qualification evidence")
    seconds, interval = args.seconds, args.interval
    require(1 <= seconds <= DAY and 1 <= interval <= min(300, seconds), "invalid duration or interval")
    with args.file.open("x", encoding="utf-8", newline="\n") as out:
        def record(row):
            print(json.dumps(dict(row, utc=utc()), allow_nan=False, separators=(",", ":")), file=out, flush=True)
            os.fsync(out.fileno())

        digest = hashlib.sha256(worker.read_bytes()).hexdigest()
        record(dict(event="start", seconds=seconds, interval=interval, revision=revision,
                    worker_sha256=digest, os=platform.platform(), replay=True, dense128=True, residual128=True,
                    auto_cpu=True, rss_limit=RSS_LIMIT, growth_limit=RSS_GROWTH))
        first = time.monotonic_ns()
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        with subprocess.Popen([worker, str(seconds), str(interval)], stdout=subprocess.PIPE,
                              creationflags=flags) as proc:
            lines = queue.Queue()
            def receive():
                for data in proc.stdout:
                    lines.put(data)
                lines.put(None)
            threading.Thread(target=receive, daemon=True).start()
            peak = 0
            ready = end = None
            prev = {"elapsed_ns": 0, "rounds": 0}
            try:
                while True:
                    data = lines.get(timeout=interval + 90)
                    if data is None:
                        break
                    row = json.loads(data)
                    peak = max(peak, peak_bytes(proc) or 0)
                    row["peak_rss"] = peak
                    record(row)
                    require(end is None, "data after completion")
                    if ready is None:
                        check_setup(row, seconds, interval, replay=True, dense128=True, residual128=True, auto_cpu=True)
                        ready = row
                    elif row["event"] == "progress":
                        check_progress(row, ready, prev)
                        prev = row
                    else:
                        check_exit(row, prev, seconds)
                        end = row
                code = proc.wait(timeout=30)
                record(dict(event="exit", code=code, peak_rss=max(peak, peak_bytes(proc) or 0),
                            worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
                            duration_ns=time.monotonic_ns() - first))
            except BaseException as exc:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                record(dict(event="aborted", reason=type(exc).__name__, code=proc.returncode))
                raise
    return verify(args.file, args.require_day)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="new JSON Lines file, or existing file with --verify")
    parser.add_argument("--worker", type=Path, default=ROOT / "zig-out/bin" / ("stress.exe" if os.name == "nt" else "stress"))
    parser.add_argument("--seconds", type=int, default=DAY)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--require-day", action="store_true")
    args = parser.parse_args()
    if args.require_day and not args.verify and args.seconds != DAY:
        parser.error("--require-day needs 86400 seconds")
    summary = verify(args.file, args.require_day) if args.verify else run(args)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
