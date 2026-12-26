"""Check repeated GPU and automatic latency changes between two three-run series."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import check_streak, qualify
else:
    import check_streak
    import qualify


def metrics(data, pool=None):
    # Pool all five workers in a matrix before computing its percentiles.
    # Keep group times intact until display to compare exact threshold ties.
    samples = defaultdict(list)
    for worker in data["runs"]:
        for row in worker["rows"]:
            case = tuple(row["case"][k] for k in ("kind", "m", "k", "n"))
            for result in row["results"]:
                if result["mode"] != "cpu":
                    key = (case, result["mode"], result["calls_per_sample"])
                    for clock in ("wall_ns", "event_ns"):
                        if result[clock]:
                            samples[key, clock].extend(result[clock])
    if pool is not None:
        for key, values in samples.items():
            pool[key].extend(values)
    return {key: qualify.stats(values) for key, values in samples.items()}


def series(paths, seen, *, pooled=None):
    qualify.require(len(paths) == 3, "expected three matrices per series")
    environment = None
    runs = []
    samples = defaultdict(list) if pooled is not None else None
    passed = 0
    for path in paths:
        data = json.loads(path.read_bytes(), object_pairs_hook=check_streak.unique_fields)
        current = check_streak.environment(data)
        if environment is None:
            environment = current
        qualify.require(current == environment, "revision or environment changed within a series")
        # Preserve failing runs for investigation. The release decision is separate.
        with redirect_stdout(StringIO()):
            passed += qualify.summarize(data, release=True)
        check_streak.check_samples(data, seen)
        runs.append(metrics(data, samples))
    if pooled is not None:
        # A single slow worker can shift the pooled p95 without changing
        # the median of three percentiles. Compute both from raw samples.
        pooled.update({key: qualify.stats(values) for key, values in samples.items()})
    print(environment[0], f"release checks {passed}/3")
    return environment, runs


def repeated(before, after, percent):
    return min(after) * 100 > median(before) * (100 + percent)


def compare(before, after, show_all=False):
    seen = set()
    old_pool, new_pool = {}, {}
    old_env, prior = series(before, seen, pooled=old_pool)
    new_env, current = series(after, seen, pooled=new_pool)
    qualify.require(old_env[0] != new_env[0], "expected different revisions")
    # The graph and kernel policies may change between revisions. Require the same
    # hardware, software and scheduling, and one policy within each series.
    qualify.require(old_env[1:-1] == new_env[1:-1], "different environments")
    print("Microseconds per call. Only per-run wall statistics determine flags.")
    print("Workload MxKxN mode metric | reference | new 1 2 3 | median change | event before after | "
          "prior 1 2 3 | pooled wall before after | pooled change | pooled event before after | flag")
    flags = 0
    for key, clock in sorted(prior[0]):
        if clock != "wall_ns":
            continue
        (kind, m, k, n), mode, calls = key
        scale = calls * 1000
        for metric, limit in (("median", 5), ("p95", 10)):
            old = [r[key, clock][metric] for r in prior]
            new = [r[key, clock][metric] for r in current]
            flag = repeated(old, new, limit)
            flags += flag
            if not (flag or show_all):
                continue
            pooled_old = old_pool[key, clock][metric]
            pooled_new = new_pool[key, clock][metric]
            events = pooled_events = "-"
            if (key, "event_ns") in prior[0]:
                events = " ".join(f"{median(r[key, 'event_ns'][metric] for r in group)/scale:.3f}"
                                  for group in (prior, current))
                pooled_events = " ".join(f"{pool[key, 'event_ns'][metric]/scale:.3f}"
                                         for pool in (old_pool, new_pool))
            print(kind, f"{m}x{k}x{n}", mode, metric, "|", f"{median(old)/scale:.3f}", "|",
                  *(f"{t/scale:.3f}" for t in new), "|", f"{median(new)/median(old)-1:+.1%}",
                  "|", events, "|", *(f"{t/scale:.3f}" for t in old), "|",
                  f"{pooled_old/scale:.3f} {pooled_new/scale:.3f}", "|", f"{pooled_new/pooled_old-1:+.1%}",
                  "|", pooled_events, "|", "REVIEW" if flag else "-")
    print(f"Repeated regressions {flags} (all three above +5% median or +10% p95)")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs=3, required=True)
    parser.add_argument("--after", type=Path, nargs=3, required=True)
    parser.add_argument("--all", action="store_true", help="Include unchanged and faster modes")
    parser.add_argument("--enforce", action="store_true", help="Exit 1 on repeated wall regressions")
    args = parser.parse_args()
    try:
        flags = compare(args.before, args.after, args.all)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if flags and args.enforce:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
