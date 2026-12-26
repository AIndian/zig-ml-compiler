"""Inspect 256 x 2048 resident latency in a series and an optional confirmation."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

if __package__:
    from . import check_streak, qualify
else:
    import check_streak
    import qualify


CASE = dict(kind="sweep", m=256, k=2048, n=2048)
# The original Replay median of three wall p95s was 62.8 microseconds.
LIMIT_NS = 62_800 * 110 // 100


def samples(worker):
    row = next(row for row in worker["rows"] if row["case"] == CASE)
    result = next(r for r in row["results"] if r["mode"] == "resident")
    return list(zip(result["wall_ns"], result["event_ns"], strict=True))


def describe(workers):
    wall, event, gaps = [], [], []
    slow = both = longest = 0
    for calls in workers:
        # Two process-local streams are never consecutive, even in one run.
        streak = 0
        for w, e in calls:
            wall.append(w)
            event.append(e)
            gaps.append(w - e)
            if w > LIMIT_NS:
                slow += 1
                both += e > LIMIT_NS
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0
    return dict(calls=len(wall), wall=qualify.stats(wall)["p95"], event=qualify.stats(event)["p95"],
                gap=qualify.stats(gaps)["p95"], slow=slow, both=both, longest=longest)


def display(label, workers):
    row = describe(workers)
    print(label, row["calls"], *(f"{row[k]/1000:.3f}" for k in ("wall", "event", "gap")),
          row["slow"], row["both"], row["longest"], "above" if row["wall"] > LIMIT_NS else "within")
    return row["wall"]


def report(paths, confirmation=()):
    qualify.require(len(paths) == 3, "expected three matrices")
    qualify.require(len(confirmation) in (0, 3), "expected three confirmation matrices")
    expected = None
    seen, resident = set(), set()
    runs = []
    passed = 0
    for path in [*paths, *confirmation]:
        data = json.loads(path.read_bytes(), object_pairs_hook=check_streak.unique_fields)
        current = check_streak.environment(data)
        if expected is None:
            expected = current
        qualify.require(current == expected, "revision or environment changed between matrices")
        with redirect_stdout(StringIO()):
            passed += qualify.summarize(data, release=True)
        check_streak.check_samples(data, seen)
        workers = [samples(worker) for worker in data["runs"]]
        for calls in workers:
            fingerprint = tuple(sorted(calls))
            qualify.require(fingerprint not in resident, "duplicate resident sample pairs")
            resident.add(fingerprint)
        runs.append(workers)

    print(expected[0], f"release checks {passed}/{len(runs)}")
    print(f"256 x 2048 resident, microseconds. Wall limit {LIMIT_NS/1000:.3f}.")
    print("Run.worker Calls WallP95 EventP95 P95(wall-event) WallOver BothOver LongestWallStreak WallP95Status")
    # The historical flag is defined for a fixed set of three matrices.
    # Report it separately for each set, even when the pooled result differs.
    below = 0
    for start in range(0, len(runs), 3):
        group = runs[start:start + 3]
        p95s = []
        for i, workers in enumerate(group, start + 1):
            for j, calls in enumerate(workers, 1):
                display(f"{i}.{j}", [calls])
            p95s.append(display(f"Run{i}", workers))
        display("Pooled", [worker for workers in group for worker in workers])
        print("Repeated wall p95 regression", "YES" if min(p95s) > LIMIT_NS else "NO")
        below += sum(p95 < LIMIT_NS for p95 in p95s)
    if confirmation:
        display("Combined", [worker for workers in runs for worker in workers])
    print(f"Matrix wall p95 strictly below {LIMIT_NS/1000:.3f} us {below}/{len(runs)}")
    return passed == below == len(runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("--confirm", type=Path, nargs=3, default=(),
                        help="Additional series from the same build and environment")
    parser.add_argument("--require-below-limit", action="store_true",
                        help="Require every matrix to pass release checks and have resident wall p95 below 69.08 us")
    args = parser.parse_args(argv)
    try:
        passed = report(args.files, args.confirm)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if args.require_below_limit and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
