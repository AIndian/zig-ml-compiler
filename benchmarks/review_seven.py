"""Check all seven FORTY limits in each of three normal-scheduling matrices."""
import argparse
import hashlib
from pathlib import Path
from statistics import median

if __package__:
    from . import review_latency as latency
else:
    import review_latency as latency


require = latency.qualify.require
WIDE = {
    latency.ROOT / "v1.0-forty-wide-1.json": "835234b96b44501441f8b9260ee27e019b74c75aa6869588425570281c5f252e",
    latency.ROOT / "v1.0-forty-wide-2.json": "6e6628e29996bae9874ba26c6a8f8097573a44e198287971fa6da206384be43a",
    latency.ROOT / "v1.0-forty-wide-3.json": "3a7a94d36229917706f5e0436532433bf11ea115458fce5f59427f1cdee4f472",
}


def references(seen):
    for path, expected in WIDE.items():
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        require(digest == expected, f"changed reference file {path.name}")
    base, reference, _, _ = latency.series(latency.BASE, seen)
    previous, auto, _, _ = latency.series(latency.PREVIOUS, seen)
    wide, old, _, perfect = latency.series(WIDE, seen)
    require(base[1:-1] == previous[1:-1] == wide[1:-1], "different reference environments")
    require(wide[0] == "a77ae1272524950bfceb163671c50ee228d600aa" and perfect, "invalid FORTY series")
    original = latency.flags(reference, auto)
    targets = latency.flags(reference, old)
    require(len(original) == 40 and len(targets & original) == 5 and len(targets - original) == 2,
            "expected five remaining and two additional FORTY regressions")
    return base, reference, original, targets


def block_counts(result, limit100):
    """Compare paired wall and event samples. Never join intervals across workers."""
    wall, event = result["wall_ns"], result["event_ns"]
    require(len(wall) == len(event) > 0, "missing paired GPU observations")
    misses = [i for i, ns in enumerate(wall) if ns * 100 > limit100]
    return (len(wall), len(misses), sum(event[i] * 100 > limit100 for i in misses),
            sum(wall[i] - event[i] > 12_000 for i in misses),
            sum(b - a == 4 for a, b in zip(misses, misses[1:])), max(0, len(misses) - 1),
            int(latency.qualify.stats(wall)["p95"] * 100 <= limit100))


def review(paths, revision=None, diagnose=False):
    seen = set()
    base, reference, original, targets = references(seen)
    def limit(key, metric):
        return median(r[key, "wall_ns"][metric] for r in reference) * (105 if metric == "median" else 110)

    counts = {key: [] for key, metric in targets if metric == "p95"}

    def observe(data):
        for run in data["runs"]:
            for row in run["rows"]:
                case = tuple(row["case"][k] for k in ("kind", "m", "k", "n"))
                for result in row["results"]:
                    key = case, result["mode"], result["calls_per_sample"]
                    if key in counts:
                        counts[key].append(block_counts(result, limit(key, "p95")))

    env, runs, _, perfect = latency.series(paths, seen, observe=observe if diagnose else None)
    require(base[1:-1] == env[1:-1], "different environments")
    require(revision is None or env[0] == revision, "unexpected checkout revision")
    current = latency.flags(reference, runs)
    print(env[0], "75/75 and release checks", "PASS" if perfect else "HOLD")
    print("Wall microseconds per call. AUTO95 identifies five earlier flags. FORTY added two.")
    print("Origin workload MxKxN mode metric | limit | runs 1 2 3 | within limit")
    passed = 0
    for target in sorted(targets | current):
        key, metric = target
        (kind, m, k, n), mode, calls = key
        scale = calls * 1000
        # Keep the same exact comparison as compare_tails.repeated, including group times.
        limit100 = limit(key, metric)
        values = [r[key, "wall_ns"][metric] for r in runs]
        hits = sum(t * 100 <= limit100 for t in values)
        group = "New" if target not in targets else "AUTO95" if target in original else "FORTY"
        print(group, kind, f"{m}x{k}x{n}", mode, metric, "|", f"{limit100 / (100 * scale):.4f}", "|",
              *(f"{t / scale:.4f}" for t in values), "|", f"{hits}/3")
        passed += target in targets and hits == 3
    if diagnose:
        print("Paired p95 diagnostics. Event and gap counts can overlap. No change to acceptance.")
        print("Workload MxKxN mode | samples wall-over event-also-over gap-over-12us four-apart intervals workers-within")
        for ((kind, m, k, n), mode, _), blocks in sorted(counts.items()):
            require(len(blocks) == 15, "missing worker blocks")
            print(kind, f"{m}x{k}x{n}", mode, "|", *map(sum, zip(*blocks, strict=True)))
    ok = perfect and passed == 7 and not current
    print(f"Within limit in all runs {passed}/7. Repeated flags cleared {len(targets-current)}/7, "
          f"remaining {len(targets & current)}, new {len(current-targets)}, total {len(current)}")
    print("Strict check", "PASS" if ok else "HOLD")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("--revision", help="Require this exact candidate Git commit SHA")
    parser.add_argument("--diagnose", action="store_true", help="Count paired GPU delays within each worker")
    parser.add_argument("--enforce", action="store_true",
                        help="Require 75/75, release and all seven limits in every run, plus no new repeated flags")
    args = parser.parse_args(argv)
    try:
        passed = review(args.files, args.revision, args.diagnose)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    if args.enforce and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
