"""Replay three or more independent 75-trial matrices from one build and host."""
import argparse
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import qualify
else:
    import qualify


def unique_fields(pairs):
    # The default JSON decoder would silently keep only the last sample array.
    fields = dict(pairs)
    qualify.require(len(fields) == len(pairs), "duplicate JSON field")
    return fields


def environment(data):
    meta = data["metadata"]
    qualify.require(re.fullmatch("[0-9a-f]{40}", meta["revision"]), "expected a full Git revision")
    qualify.require(meta["processes"] == 5 and meta["balanced"] is False
                    and meta["build"] == qualify.BUILD, "expected a standard five-process build")
    qualify.require(all(isinstance(meta[key], str) and meta[key] for key in ("os", "zig", "processor"))
                    and isinstance(meta["gpus"], list) and meta["gpus"]
                    and all(isinstance(g, str) and g for g in meta["gpus"]),
                    "missing host or GPU information")
    worker = data["runs"][0]
    gpu = worker["rows"][0]["gpu"]
    qualify.require(all(type(gpu.get(key)) is int and gpu[key] >= 0
                        for key in ("device", "major", "minor", "driver", "runtime", "cublas_lt")),
                    "missing CUDA configuration")
    for run in data["runs"]:
        qualify.require(run["scheduling"] == worker["scheduling"]
                        and qualify.normal_schedule(run["scheduling"]), "inconsistent or restricted scheduling")
        qualify.require(all("mode_order" in row for row in run["rows"]), "missing timing order")
    # summarize checks every worker against the first for each sweep shape.
    # A compact-capable build can still use the original layout on some CPUs.
    compact = None
    if "compact_weights" in meta:
        compact = tuple(sorted((r["case"]["m"], r["case"]["k"], r["case"]["n"])
                               for r in worker["rows"] if r["case"]["kind"] == "sweep"
                               and r["decision"]["cpu_compact"]))
    return (meta["revision"], meta["os"], meta["zig"], meta["processor"], meta["gpus"],
            gpu, worker["scheduling"], (qualify.uses_replay(data), meta.get("dense128"),
                                        meta.get("residual128"), meta.get("tune_latency"),
                                        meta.get("latency_windows"), meta.get("queued_replay"), meta.get("split_k"),
                                        meta.get("adaptive_submission"), meta.get("tail_tuning"), meta.get("width128"),
                                        compact, meta.get("queued_width"), meta.get("kernel_transfers"),
                                        meta.get("timed_replay"), meta.get("captured_completion"),
                                        meta.get("packed_queue_width"), meta.get("auto_wide"), meta.get("tiny"),
                                        meta.get("extended_tuning"), meta.get("stream_transfers"),
                                        meta.get("guarded_submission")))


def check_samples(data, seen):
    # Ignore file names, JSON formatting, worker order and changing telemetry.
    # Even one copied trial reuses the same 3,000 host latency measurements.
    for worker in data["runs"]:
        for row in worker["rows"]:
            if row["case"]["kind"] == "sweep":
                times = {r["mode"]: r["wall_ns"] for r in row["results"]}
                samples = [sorted(times[mode]) for mode in ("cpu", "host", "auto")]
                digest = hashlib.sha256(json.dumps(samples).encode()).digest()
                qualify.require(digest not in seen, "duplicate trial samples")
                seen.add(digest)


def audit(paths, revision=None):
    qualify.require(len(paths) >= 3, "supply at least three matrices")
    expected = None
    seen = set()
    passed = 0
    for path in paths:
        print("Replaying", path)
        data = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
        current = environment(data)
        if expected is None:
            expected = current
        qualify.require(current == expected, "revision or environment changed between matrices")
        qualify.require(revision is None or current[0] == revision, "unexpected checkout revision")
        ok = qualify.summarize(data, release=True)
        check_samples(data, seen)
        print("Matrix", path, "PASS" if ok else "HOLD")
        passed += ok
    print(f"Independent release checks {passed}/{len(paths)} at {expected[0]}")
    return passed == len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--revision", help="Require this exact Git commit SHA in every file")
    args = parser.parse_args()
    try:
        passed = audit(args.files, args.revision)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
