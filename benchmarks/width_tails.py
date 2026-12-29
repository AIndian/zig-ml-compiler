"""Check width-128 GPU latency against the fixed pre-regression reference."""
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


# Median of the three v1.0-events-confirm runs, plus compare_tails.py's allowance.
TARGETS = (
    (4, 128, "host", "median", 23_600 * 105 // 100),
    (256, 128, "resident", "p95", 42_800 * 110 // 100),
)


def samples(data, batch, mode, seen, width=128):
    case = dict(kind="sweep", m=batch, k=width, n=width)
    calls = []
    for worker in data["runs"]:
        row = next(r for r in worker["rows"] if r["case"] == case)
        result = next(r for r in row["results"] if r["mode"] == mode)
        # Detect copied wall samples even if the event or dispatch data changed.
        fingerprint = mode, tuple(sorted(result["wall_ns"]))
        qualify.require(fingerprint not in seen, f"duplicate {mode} wall samples")
        seen.add(fingerprint)
        calls.append(result)
    return calls


def display(label, runs, metric, limit):
    # Pool raw calls before computing each statistic. CUDA events are diagnostic.
    wall = [t for run in runs for worker in run for t in worker["wall_ns"]]
    event = [t for run in runs for worker in run for t in worker["event_ns"]]
    value = qualify.stats(wall)[metric]
    columns = [label, len(wall), f"{value/1000:.4f}"]
    if event:
        columns.append(f"{qualify.stats(event)[metric]/1000:.4f}")
    print(*columns, "within" if value <= limit else "above")
    return value <= limit


def report(paths, confirmation=(), *, enforce=False, require_all=False, targets=TARGETS):
    qualify.require(len(paths) == 3 and len(confirmation) in (0, 3), "expected three matrices per series")
    expected = None
    trials, timings = set(), set()
    # Different shapes can share the same mode and metric.
    runs = {target: [] for target in targets}
    passed = 0
    for path in [*paths, *confirmation]:
        data = json.loads(path.read_bytes(), object_pairs_hook=check_streak.unique_fields)
        current = check_streak.environment(data)
        if expected is None:
            expected = current
        qualify.require(current == expected, "revision or environment changed between matrices")
        with redirect_stdout(StringIO()):
            passed += qualify.summarize(data, release=True)
        check_streak.check_samples(data, trials)
        for (batch, width, mode, _, _), values in runs.items():
            values.append(samples(data, batch, mode, timings, width))

    count = len(paths) + len(confirmation)
    print(expected[0], f"release checks {passed}/{count}")
    ok = passed == count
    for (batch, width, mode, metric, limit), values in runs.items():
        print(f"{batch} x {width} {mode} {metric}, microseconds. Wall limit {limit/1000:.3f}.")
        print("Run Calls Wall Status" if mode == "auto" else "Run Calls Wall Event Status")
        for start in range(0, count, 3):
            group = values[start:start + 3]
            hits = sum(display(f"Run{i}", [run], metric, limit) for i, run in enumerate(group, start + 1))
            display("Pooled", group, metric, limit)
            print(f"Within limit {hits}/3. Repeated wall regression", "NO" if hits else "YES")
            if hits == 0 or (require_all and hits < 3):
                ok = False
        if confirmation:
            display("Combined", values, metric, limit)
    return ok or not (enforce or require_all)


def main(argv=None, *, targets=TARGETS, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("--confirm", type=Path, nargs=3, default=(),
                        help="Additional series from the same build and environment")
    parser.add_argument("--enforce", action="store_true",
                        help="Require release checks and no repeated regression in either series")
    parser.add_argument("--require-all", action="store_true",
                        help="Require release checks and both wall targets in every matrix")
    args = parser.parse_args(argv)
    try:
        passed = report(args.files, args.confirm, enforce=args.enforce, require_all=args.require_all, targets=targets)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
