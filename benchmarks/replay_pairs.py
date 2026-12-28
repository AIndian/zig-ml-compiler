"""Summarize a diagnostic replay-pairs run. This is separate from release scoring."""
import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .qualify import require, stats, validate_submission, validate_tuning
else:
    from qualify import require, stats, validate_submission, validate_tuning


def validate_latency(row, kind, candidate, comparison):
    single = comparison != "latency" or candidate
    limit = (10 if comparison == "tails" and candidate else 8) << 20
    require(row.get("comparison") == comparison and row.get("dense128") is False
            and row.get("residual128") is False and row.get("fused") is True
            and row.get("tune") is (kind == "large") and row.get("tune_latency") is single,
            "wrong tuning policy or fused epilogue")
    require(type(row.get("algorithm_id")) is int and row["algorithm_id"] >= 0
            and type(row.get("workspace_bytes")) is int and 0 <= row["workspace_bytes"] <= limit
            and "tuning" in row, "missing algorithm evidence")
    report = row["tuning"]
    if kind == "large" or single:
        validate_tuning(row, single)
        require(comparison == "latency" or "split_k_index" in report, "missing split-K evidence")
        ids = report.get("ids", [])
        require(len(ids) >= report["count"] and ids[report["selected"]] == row["algorithm_id"],
                "wrong algorithm ID")
    else:
        require(report is None, "sweep baseline must use the first heuristic")
    return row["algorithm_id"], row["workspace_bytes"], report


def validate_width128(row, mode, candidate):
    packed = mode == "host" or candidate
    require(row.get("comparison") == "width128" and row.get("dense128") is packed
            and row.get("residual128") is False and row.get("fused") is True
            and row.get("tune") is False and row.get("tune_latency") is False
            and row.get("split_k_enabled") is False and row.get("tail_tuning") is False
            and "tuning" in row and row["tuning"] is None, "wrong width-128 kernel or tuning policy")
    require(type(row.get("idle_ms")) is int and row["idle_ms"] == 0 and "submission" in row
            and row["submission"] is None, "unexpected or missing width-128 submission evidence")
    algo, workspace = row.get("algorithm_id"), row.get("workspace_bytes")
    require(type(algo) is int and type(workspace) is int and 0 <= workspace <= 8 << 20
            and ((algo == -1 and workspace == 0) if packed else algo >= 0),
            "wrong width-128 algorithm or workspace")
    return algo, workspace


def summarize(rows, *, dense128=False, residual128=False, latency=False, queue=False, split_k=False,
              submission=False, tails=False, width128=False, additional=()):
    require(sum((dense128, residual128, latency, queue, split_k, submission, tails, width128)) <= 1,
            "specify one comparison")
    adaptive = submission or tails
    cases = [("sweep", 1, 128, "queued"), ("sweep", 16, 128, "queued"),
             ("sweep", 64, 128, "host"), ("sweep", 64, 2048, "resident"),
             ("residual", 16, 128, "host"), ("residual", 16, 128, "resident")]
    if dense128:
        cases = cases[:3]
    elif residual128:
        cases = cases[-2:] + [("residual", 16, 128, "queued")]
    elif latency:
        cases = [("large", 1024, 1024, "direct"), ("large", 1024, 1024, "resident"),
                 ("sweep", 256, 2048, "resident")]
    elif split_k or adaptive:
        cases = [("sweep", 256, 2048, "resident")]
    elif width128:
        cases = [("sweep", 1, 128, "host"), ("sweep", 4, 128, "host"), ("sweep", 256, 128, "resident")]
    elif queue:
        cases = [("sweep", m, 128, "queued") for m in (1, 4, 16, 64)]
        cases.append(("residual", 16, 128, "queued"))
    reports = [rows, *additional]
    require(all(len(report) == len(cases) * 40 for report in reports), "expected 20 complete pairs per case")
    fingerprints = set()
    for report in reports:
        fingerprint = tuple(tuple(row["wall_ns"]) for row in report)
        require(fingerprint not in fingerprints, "reused wall samples")
        fingerprints.add(fingerprint)
    if width128:
        print("Microseconds per call with replay. Host compares ordinary and mapped output on the same packed "
              "kernel. Resident compares cuBLASLt and the packed kernel. Wins count lower candidate wall times.")
    elif tails:
        print("Microseconds per call, 8 MiB with single handoff then 10 MiB with burst handoff. "
              "Timings and wins include fallback on either side.")
    elif submission:
        print("Microseconds per call, local then adaptive submission on the same tuned model. "
              "Wins count lower adaptive wall times per pair.")
    elif split_k:
        print("Microseconds per call, latency tuning first without and then with the split-K option. "
              "Pooled timings and paired changes include fallback. Wins count only pairs that used split-K.")
    elif queue:
        print("Microseconds per call, single replay then queued replay with the same packed kernel. "
              "Wins count lower queued replay wall times per pair.")
    elif latency:
        print("Microseconds per call, baseline (grouped tuning on square, first heuristic on sweep) "
              "then single-call tuning. Wins count lower single-call tuned wall times per pair.")
    elif dense128 or residual128:
        kernels = "cuBLASLt plus add then packed residual128" if residual128 else "cuBLASLt then packed dense128"
        print(f"Microseconds per call, {kernels}, both with graph replay. "
              "Wins count lower packed wall times per pair.")
    else:
        print("Microseconds per call, ordinary then replay. Wins count lower replay wall times per pair.")
    print("Case | mode | statistic | pooled wall | pooled event | wins | median paired change")
    selections = {}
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
            replay = mode != "direct" and (latency or split_k or adaptive or dense128 or residual128
                                          or queue or width128 or candidate)
            require(row["pair"] == pair and row["position"] == position and row["replay"] is replay,
                    "wrong pair order")
            # Older pairs predate combined submissions. New queue comparisons
            # must record the actual graph state even on the baseline side.
            mapped = row.get("mapped_output_bytes", None if width128 else 0)
            expected_bytes = m * width * 4 if width128 and mode == "host" and candidate else 0
            require(type(mapped) is int and mapped == expected_bytes, "wrong mapped output size or path")
            require(row.get("queued_replay", None if queue or split_k or adaptive or width128 else False)
                    is (queue and candidate),
                    "wrong queued replay path")
            require(row.get("split_k_enabled", False) is (adaptive or (split_k and candidate))
                    and (not split_k or "split_k_enabled" in row),
                    "wrong split-K policy")
            require(row.get("tail_tuning", None if tails else False) is (tails and candidate),
                    "wrong tail tuning policy")
            if adaptive:
                require(type(row.get("idle_ms")) is int and row["idle_ms"] == (10 if pair % 4 < 2 else 0)
                        and "submission" in row, "missing submission evidence or wrong idle interval")
                record = row["submission"]
                expected = (pair + 1) * 1020 if tails or candidate else 0
                validate_submission(record, expected, burst=tails and candidate)
                if expected and pair:
                    previous = blocks[candidate][-1]["submission"]
                    require(all(0 <= record[k] - previous[k] <= 1020 for k in record),
                            "invalid submission counter progression")
            else:
                require(row.get("submission") is None and row.get("idle_ms", 0) == 0, "unexpected submission probe")
            if width128:
                selection = validate_width128(row, mode, candidate)
                key = j // 40, m, candidate
                require(selections.setdefault(key, selection) == selection, "algorithm changed after preparation")
            elif queue:
                require(row.get("comparison") == "queue" and row.get("dense128") is True
                        and row.get("residual128") is (kind == "residual") and row.get("fused") is True
                        and row.get("tune") is False and row.get("tune_latency") is False
                        and "tuning" in row and row["tuning"] is None and row.get("algorithm_id") == -1
                        and type(row.get("workspace_bytes")) is int and row["workspace_bytes"] == 0,
                        "queued replay requires the same packed kernel")
            elif latency or split_k or adaptive:
                comparison = "tails" if tails else "submission" if submission else "split_k" if split_k else "latency"
                selection = validate_latency(row, kind, candidate, comparison)
                # Only --submission shares one model across both paths.
                # The two square modes in --latency share a model per side.
                key = j // 40, kind, candidate and not submission
                require(selections.setdefault(key, selection) == selection, "algorithm changed after preparation")
            elif residual128:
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
        if adaptive:
            # Only the final snapshot per process contributes to totals.
            sides = [(0, "Previous"), (1, "Candidate")] if tails else [(1, "Adaptive")]
            for side, label in sides:
                final = [row["submission"] for row in blocks[side] if row["pair"] == 19]
                print(label, "totals including warmups", *(f"{key}={sum(r[key] for r in final)}"
                      for key in ("local_calls", "worker_calls", "switches", "slow_starts")))
        if split_k or tails:
            # One immutable choice per process, repeated for all 20 pairs.
            tuned = [selections[j, kind, True][2] for j in range(len(reports))]
            index = "split_k_five_index" if tails else "split_k_index"
            label = "Five-way split-K" if tails else "Split-K"
            offered = sum(t[index] is not None for t in tuned)
            selected = [t[index] == t["selected"] for t in tuned]
            print(f"{label} offered in {offered}/{len(tuned)} processes, selected in {sum(selected)}/{len(tuned)}.")
        for metric in (("median", "p95", "p99") if tails or width128 else ("median", "p95")):
            def display(clock):
                return " ".join(f"{stats([v for r in path for v in r[clock]])[metric]/group/1000:.3f}"
                                for path in blocks)
            changes = [stats(new["wall_ns"])[metric] / stats(old["wall_ns"])[metric] - 1
                       for old, new in zip(*blocks, strict=True)]
            eligible = [v for j, v in enumerate(changes) if selected[j // 20]] if split_k else changes
            wins = f"{sum(v < 0 for v in eligible)}/{len(eligible)}" if eligible else "n/a"
            print(kind, f"{m}x{width}", "|", mode, "|", metric, "|", display("wall_ns"),
                  "|", display("event_ns"), "|", wins, "|", f"{median(changes):+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="One or more matching diagnostic runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense128", action="store_true", help="Compare replayed cuBLASLt and packed kernels")
    mode.add_argument("--residual128", action="store_true", help="Compare replayed cuBLASLt plus add and fused residual")
    mode.add_argument("--latency", action="store_true", help="Compare prior cuBLASLt selection and single-call tuning")
    mode.add_argument("--queue", action="store_true", help="Compare single and queued replay of packed kernels")
    mode.add_argument("--split-k", action="store_true", help="Compare latency tuning without and with split-K")
    mode.add_argument("--submission", action="store_true", help="Compare local and adaptive resident submission")
    mode.add_argument("--tails", action="store_true", help="Compare single and burst handoffs with 8 and 10 MiB tuning")
    mode.add_argument("--width128", action="store_true", help="Compare mapped host output and packed resident kernels")
    args = parser.parse_args()
    first, *others = [[json.loads(line) for line in path.read_bytes().splitlines()] for path in args.reports]
    summarize(first, dense128=args.dense128, residual128=args.residual128, latency=args.latency,
              queue=args.queue, split_k=args.split_k, submission=args.submission, tails=args.tails,
              width128=args.width128, additional=others)
