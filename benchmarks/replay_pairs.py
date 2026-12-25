"""Summarize a diagnostic replay-pairs run. This is separate from release scoring."""
import argparse
import json
from pathlib import Path

if __package__:
    from .qualify import require, stats
else:
    from qualify import require, stats


def summarize(rows):
    cases = [("sweep", 1, 128, "queued"), ("sweep", 16, 128, "queued"),
             ("sweep", 64, 128, "host"), ("sweep", 64, 2048, "resident"),
             ("residual", 16, 128, "host"), ("residual", 16, 128, "resident")]
    require(len(rows) == len(cases) * 40, "expected 20 complete pairs per case")
    print("Microseconds per call, ordinary then replay. Wins count lower replay wall times per pair.")
    print("Case | mode | statistic | wall | event | wins")
    for i, (kind, m, width, mode) in enumerate(cases):
        group = 50 if mode == "queued" else 1
        blocks = [[], []]
        for j, row in enumerate(rows[i*40:(i+1)*40]):
            pair, position = divmod(j, 2)
            replay = (pair + position) % 2 == 1
            require(row["case"] == dict(kind=kind, m=m, k=width, n=width) and row["mode"] == mode
                    and row["gpu"] == rows[0]["gpu"] and row["checked"] == m * width,
                    "wrong case, device or output count")
            require(row["pair"] == pair and row["position"] == position and row["replay"] is replay,
                    "wrong pair order")
            require(row["warmups"] == 20 and row["calls_per_sample"] == group, "wrong block size")
            for clock in ("wall_ns", "event_ns"):
                values = row[clock]
                require(len(values) * group == 1000 and all(type(v) is int and v > 0 for v in values),
                        "invalid samples")
            blocks[replay].append(row)
        for metric in ("median", "p95"):
            def display(clock):
                return " ".join(f"{stats([v for r in path for v in r[clock]])[metric]/group/1000:.3f}"
                                for path in blocks)
            wins = sum(stats(graph["wall_ns"])[metric] < stats(plain["wall_ns"])[metric]
                       for plain, graph in zip(*blocks, strict=True))
            print(kind, f"{m}x{width}", "|", mode, "|", metric, "|", display("wall_ns"),
                  "|", display("event_ns"), "|", f"{wins}/20")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    summarize([json.loads(line) for line in args.report.read_bytes().splitlines()])
