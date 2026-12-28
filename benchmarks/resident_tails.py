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


def report(paths, confirmation=(), *, require_below_limit=True, require_workers=False, max_pooled_p99_ns=None):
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
    below = workers_below = 0
    for start in range(0, len(runs), 3):
        group = runs[start:start + 3]
        p95s = []
        for i, workers in enumerate(group, start + 1):
            for j, calls in enumerate(workers, 1):
                workers_below += display(f"{i}.{j}", [calls]) < LIMIT_NS
            p95s.append(display(f"Run{i}", workers))
        display("Pooled", [worker for workers in group for worker in workers])
        print("Repeated wall p95 regression", "YES" if min(p95s) > LIMIT_NS else "NO")
        below += sum(p95 < LIMIT_NS for p95 in p95s)
    all_workers = [worker for workers in runs for worker in workers]
    if confirmation:
        display("Combined", all_workers)
    # Compute one p99 from the raw calls, including all confirmation workers.
    p99 = qualify.stats([wall for calls in all_workers for wall, _ in calls])["p99"]
    print(f"Matrix wall p95 strictly below {LIMIT_NS/1000:.3f} us {below}/{len(runs)}")
    print(f"Worker wall p95 strictly below {LIMIT_NS/1000:.3f} us {workers_below}/{len(all_workers)}")
    print(f"Combined wall p99 {p99/1000:.3f} us ({p99} ns)")
    if max_pooled_p99_ns is not None:
        print(f"Combined wall p99 strictly below {max_pooled_p99_ns} ns",
              "YES" if p99 < max_pooled_p99_ns else "NO")
    return ((not (require_below_limit or require_workers) or passed == below == len(runs))
            and (not require_workers or workers_below == len(all_workers))
            and (max_pooled_p99_ns is None or p99 < max_pooled_p99_ns))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("--confirm", type=Path, nargs=3, default=(),
                        help="Additional series from the same build and environment")
    parser.add_argument("--require-below-limit", action="store_true",
                        help="Require every matrix to pass release checks and have resident wall p95 below 69.08 us")
    parser.add_argument("--require-workers", action="store_true",
                        help="Require --require-below-limit checks and every worker wall p95 below 69.08 us")
    parser.add_argument("--max-pooled-p99-ns", type=int, metavar="NS",
                        help="Require the wall p99 pooled over all supplied calls to be strictly below NS")
    args = parser.parse_args(argv)
    if args.max_pooled_p99_ns is not None and args.max_pooled_p99_ns <= 0:
        parser.error("--max-pooled-p99-ns must be a positive integer")
    try:
        passed = report(args.files, args.confirm, require_below_limit=args.require_below_limit,
                        require_workers=args.require_workers, max_pooled_p99_ns=args.max_pooled_p99_ns)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
