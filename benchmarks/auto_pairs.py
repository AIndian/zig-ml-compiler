"""Verify and summarize paired full and compact CPU dispatch blocks."""
import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .check_streak import unique_fields
    from .qualify import require, stats
else:
    from check_streak import unique_fields
    from qualify import require, stats


CASES = ((1, 512), (64, 128))


def summarize(reports):
    require(reports and all(len(rows) == 40 * len(CASES) for rows in reports),
            "expected 20 complete pairs per case")
    seen = set()
    print("Case | metric | pooled full / compact (us) | compact wins | median paired change")
    for index, (m, width) in enumerate(CASES):
        blocks = [[], []]
        for rows in reports:
            decisions = [None, None]
            for j, row in enumerate(rows[index*40:(index+1)*40]):
                pair, position = divmod(j, 2)
                side = (pair + position) % 2
                require(row["case"] == dict(kind="sweep", m=m, k=width, n=width)
                        and row["checked"] == m*width and row["warmups"] == 20
                        and row["precision"] == "fp32" and row["optimize"] == "fast", "wrong workload")
                require(row["pair"] == pair and row["position"] == position, "wrong pair order")
                d = row["decision"]
                require(d["cache_hit"] is True and d["device"] == "cpu" and d["reason"] == "measured"
                        and 0 < d["cpu_ns"] <= d["cuda_ns"] and d["cpu_compact"] is bool(side)
                        and d["cpu_packed_bytes"] == width*width*(2 if side else 4), "wrong CPU path")
                require(decisions[side] is None or d == decisions[side], "decision changed after calibration")
                decisions[side] = d
                wall = row["wall_ns"]
                require(len(wall) == 1000 and all(type(v) is int and v > 0 for v in wall), "bad samples")
                fingerprint = tuple(wall)
                require(fingerprint not in seen, "reused timing block")
                seen.add(fingerprint)
                blocks[side].append(wall)

        pooled = [stats([v for block in path for v in block]) for path in blocks]
        pairs = [(stats(a), stats(b)) for a, b in zip(*blocks, strict=True)]
        for metric in ("median", "p95", "p99"):
            changes = [b[metric]/a[metric] - 1 for a, b in pairs]
            times = " ".join(f"{s[metric]/1000:.3f}" for s in pooled)
            print(f"{m}x{width} | {metric} | {times} | {sum(v < 0 for v in changes)}/{len(changes)} "
                  f"| {median(changes):+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        summarize([[json.loads(line, object_pairs_hook=unique_fields) for line in path.read_bytes().splitlines()]
                   for path in args.reports])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(f"Invalid paired evidence: {exc}")
