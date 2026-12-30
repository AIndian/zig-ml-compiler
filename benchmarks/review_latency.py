"""Track the 40 AUTO95 regressions and new misses against the same pre-regression runs."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import check_streak, compare_tails, qualify
else:
    import check_streak
    import compare_tails
    import qualify


ROOT = Path(__file__).resolve().parent
BASE = [ROOT / f"v1.0-narrow-confirm{i}.json" for i in range(1, 4)]
PREVIOUS = [ROOT / f"v1.0-auto95-{i}.json" for i in range(1, 4)]


def score(data, seen):
    # Automatic timings on tiny workloads can be identical at the host clock's
    # resolution. Check whole dispatch trials, then check GPU blocks separately.
    check_streak.check_samples(data, seen)
    passes = 0
    for worker in data["runs"]:
        for row in worker["rows"]:
            results = {r["mode"]: r for r in row["results"]}
            if row["case"]["kind"] == "sweep":
                passes += qualify.dispatch_ratios(row, results)[0] <= 1.10
            for mode, block in results.items():
                if block["event_ns"]:
                    fingerprint = mode, tuple(sorted(block["wall_ns"]))
                    qualify.require(fingerprint not in seen, f"duplicate {mode} wall samples")
                    seen.add(fingerprint)
    return passes


def series(paths, seen):
    qualify.require(len(paths) == 3, "expected three matrices")
    expected = None
    runs = []
    pool = defaultdict(list)
    perfect = True
    for path in paths:
        data = json.loads(path.read_bytes(), object_pairs_hook=check_streak.unique_fields)
        env = check_streak.environment(data)
        if expected is None:
            expected = env
        qualify.require(env == expected, "revision or environment changed within a series")
        with redirect_stdout(StringIO()):
            released = qualify.summarize(data, release=True)
        trials = score(data, seen)
        print(path.name, f"{trials}/75", "release PASS" if released else "release HOLD")
        perfect &= released and trials == 75
        runs.append(compare_tails.metrics(data, pool))
    return expected, runs, {key: qualify.stats(times) for key, times in pool.items()}, perfect


def flags(reference, runs):
    result = set()
    for key, clock in reference[0]:
        if clock != "wall_ns":
            continue
        for metric, limit in (("median", 5), ("p95", 10)):
            before = [r[key, clock][metric] for r in reference]
            after = [r[key, clock][metric] for r in runs]
            if compare_tails.repeated(before, after, limit):
                result.add((key, metric))
    return result


def review(paths):
    seen = set()
    base, reference, base_pool, _ = series(BASE, seen)
    previous, old, _, _ = series(PREVIOUS, seen)
    qualify.require(base[0] == "0a754552c8eda623d07c3285078e4427e16a830c" and
                    previous[0] == "48e5fe589c3319e5513ee342e0bc06c1dae34ab4", "wrong reference revisions")
    original = flags(reference, old)
    qualify.require(len(original) == 40, "expected 40 AUTO95 regressions")
    env, runs, pool, perfect = series(paths, seen)
    qualify.require(base[1:-1] == previous[1:-1] == env[1:-1], "different environments")
    current = flags(reference, runs)

    print(env[0], "75/75 and release checks", "PASS" if perfect else "HOLD")
    print("Microseconds per call. Repeated flags use per-run wall times only.")
    print("Status workload MxKxN mode metric | reference | runs 1 2 3 | pooled wall before after | "
          "pooled event before after")
    for key, metric in sorted(current):
        (kind, m, k, n), mode, calls = key
        scale = calls * 1000
        before = median(r[key, "wall_ns"][metric] for r in reference)
        wall = [r[key, "wall_ns"][metric] for r in runs]
        pooled = [p[key, "wall_ns"][metric] for p in (base_pool, pool)]
        event = "-"
        if (key, "event_ns") in pool:
            event = " ".join(f"{p[key, 'event_ns'][metric]/scale:.3f}" for p in (base_pool, pool))
        print("remaining" if (key, metric) in original else "new", kind, f"{m}x{k}x{n}", mode, metric,
              "|", f"{before/scale:.3f}", "|", *(f"{t/scale:.3f}" for t in wall),
              "|", *(f"{t/scale:.3f}" for t in pooled), "|", event)
    print(f"AUTO95 cleared {len(original-current)}/40, remaining {len(original & current)}/40, "
          f"new {len(current-original)}, total repeated flags {len(current)}")
    return perfect and not current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("--enforce", action="store_true",
                        help="Require 75/75 and all release checks in each run, and zero repeated regressions")
    args = parser.parse_args(argv)
    try:
        passed = review(args.files)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if args.enforce and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
