"""Summarize a diagnostic replay-pairs run. This is separate from release scoring."""
import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .qualify import require, stats
else:
    from qualify import require, stats


def summarize(rows, *, dense128=False, residual128=False, additional=()):
    require(not (dense128 and residual128), "specify one kernel comparison")
    cases = [("sweep", 1, 128, "queued"), ("sweep", 16, 128, "queued"),
             ("sweep", 64, 128, "host"), ("sweep", 64, 2048, "resident"),
             ("residual", 16, 128, "host"), ("residual", 16, 128, "resident")]
    if dense128:
        cases = cases[:3]
    elif residual128:
        cases = cases[-2:] + [("residual", 16, 128, "queued")]
    reports = [rows, *additional]
    require(all(len(report) == len(cases) * 40 for report in reports), "expected 20 complete pairs per case")
    fingerprints = set()
    for report in reports:
        fingerprint = tuple(tuple(row["wall_ns"]) for row in report)
        require(fingerprint not in fingerprints, "reused wall samples")
        fingerprints.add(fingerprint)
    if dense128 or residual128:
        kernels = "cuBLASLt plus add then packed residual128" if residual128 else "cuBLASLt then packed dense128"
        print(f"Microseconds per call, {kernels}, both with graph replay. "
              "Wins count lower packed wall times per pair.")
    else:
        print("Microseconds per call, ordinary then replay. Wins count lower replay wall times per pair.")
    print("Case | mode | statistic | pooled wall | pooled event | wins | median paired change")
    for i, (kind, m, width, mode) in enumerate(cases):
        group = 50 if mode == "queued" else 1
        blocks = [[], []]
        samples = (row for report in reports for row in report[i*40:(i+1)*40])
        for j, row in enumerate(samples):
            pair, position = divmod(j % 40, 2)
            candidate = (pair + position) % 2 == 1
            require(row["case"] == dict(kind=kind, m=m, k=width, n=width) and row["mode"] == mode
                    and row["gpu"] == rows[0]["gpu"] and row["checked"] == m * width,
                    "wrong case, device or output count")
            require(row["pair"] == pair and row["position"] == position
                    and row["replay"] is (dense128 or residual128 or candidate),
                    "wrong pair order")
            if residual128:
                require(row.get("comparison") == "residual128" and row.get("dense128") is candidate
                        and row.get("residual128") is candidate,
                        "expected alternating cuBLASLt plus add and packed residual128 kernels")
            elif dense128:
                require(row.get("comparison") == "dense128" and row.get("dense128") is candidate
                        and row.get("residual128", False) is False,
                        "expected alternating cuBLASLt and packed dense128 kernels")
            else:
                # Older dispatch comparisons predate the packed kernel.
                require(row.get("comparison", "replay") == "replay"
                        and row.get("dense128") is rows[i*40].get("dense128")
                        and row.get("residual128") is rows[i*40].get("residual128")
                        and row.get("residual128", False) is (kind == "residual" and row.get("dense128", False)),
                        "dispatch pair must use the same kernel")
            require(row["warmups"] == 20 and row["calls_per_sample"] == group, "wrong block size")
            for clock in ("wall_ns", "event_ns"):
                values = row[clock]
                require(len(values) * group == 1000 and all(type(v) is int and v > 0 for v in values),
                        "invalid samples")
            blocks[candidate].append(row)
        for metric in ("median", "p95"):
            def display(clock):
                return " ".join(f"{stats([v for r in path for v in r[clock]])[metric]/group/1000:.3f}"
                                for path in blocks)
            changes = [stats(new["wall_ns"])[metric] / stats(old["wall_ns"])[metric] - 1
                       for old, new in zip(*blocks, strict=True)]
            wins = sum(change < 0 for change in changes)
            print(kind, f"{m}x{width}", "|", mode, "|", metric, "|", display("wall_ns"),
                  "|", display("event_ns"), "|", f"{wins}/{len(changes)}", "|", f"{median(changes):+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="One or more matching diagnostic runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense128", action="store_true", help="Compare replayed cuBLASLt and packed kernels")
    mode.add_argument("--residual128", action="store_true", help="Compare replayed cuBLASLt plus add and fused residual")
    args = parser.parse_args()
    first, *others = [[json.loads(line) for line in path.read_bytes().splitlines()] for path in args.reports]
    summarize(first, dense128=args.dense128, residual128=args.residual128, additional=others)
