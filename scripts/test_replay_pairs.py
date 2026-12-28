"""Offline verification of kernel, tuning and queued replay comparisons."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import replay_pairs
finally:
    sys.path.pop(0)


def residual_rows():
    rows = []
    for mode in ("host", "resident", "queued"):
        group = 50 if mode == "queued" else 1
        for index in range(40):
            pair, position = divmod(index, 2)
            fused = (pair + position) % 2 == 1
            times = [group * (1000 if fused else 2000)] * (1000 // group)
            rows.append(dict(case=dict(kind="residual", m=16, k=128, n=128), gpu={}, mode=mode,
                             warmups=20, checked=2048, pair=pair, position=position,
                             replay=True, comparison="residual128", dense128=fused, residual128=fused,
                             calls_per_sample=group, wall_ns=times, event_ns=times))
    return rows


class ResidualPairs(unittest.TestCase):
    def test_both_kernels_replay_and_queue_statistics_are_per_call(self):
        rows = residual_rows()
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows, residual128=True)
        for mode in ("host", "resident", "queued"):
            self.assertIn(f"16x128 | {mode} | p95 | 2.000 1.000 | 2.000 1.000 | 20/20", text.getvalue())

    def test_reject_mislabeled_paths_and_missing_fusion_evidence(self):
        rows = residual_rows()
        for index, field, value in ((0, "replay", False), (1, "comparison", "dense128"),
                                    (2, "dense128", False), (80, "residual128", True),
                                    (81, "residual128", False), (82, "calls_per_sample", 1)):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, residual128=True)
        del rows[0]["residual128"]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "residual128"):
            replay_pairs.summarize(rows, residual128=True)


def latency_rows():
    rows = []
    for kind, m, width, mode in (("large", 1024, 1024, "direct"), ("large", 1024, 1024, "resident"),
                                 ("sweep", 256, 2048, "resident")):
        for index in range(40):
            pair, position = divmod(index, 2)
            candidate = (pair + position) % 2 == 1
            report = None
            if kind == "large" or candidate:
                report = dict(count=2, ids=[20, 21], selected=int(candidate), workspace_bytes=[0, 0],
                              median_ns=[1000, 1050], single_p95_ns=[1500, 1100] if candidate else [0, 0])
            times = [1000 if candidate else 2000] * 1000
            rows.append(dict(case=dict(kind=kind, m=m, k=width, n=width), gpu={}, mode=mode,
                             warmups=20, checked=m*width, pair=pair, position=position,
                             replay=mode == "resident", comparison="latency", dense128=False, residual128=False,
                             tune=kind == "large", tune_latency=candidate, tuning=report, fused=True,
                             algorithm_id=21 if candidate else 20, workspace_bytes=0,
                             calls_per_sample=1, wall_ns=times, event_ns=times))
    return rows


class LatencyPairs(unittest.TestCase):
    def test_square_and_sweep_modes(self):
        rows = latency_rows()
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows, latency=True)
        for case in ("1024x1024 | direct", "1024x1024 | resident", "256x2048 | resident"):
            self.assertIn(f"{case} | p95 | 2.000 1.000 | 2.000 1.000 | 20/20", text.getvalue())

    def test_require_identical_controls_and_correct_tuning(self):
        rows = latency_rows()
        for index, field, value in ((0, "replay", True), (41, "replay", False), (0, "tune", False),
                                    (2, "tune_latency", False), (0, "fused", False), (2, "algorithm_id", 20),
                                    (1, "tuning", rows[0]["tuning"]), (41, "mode", "direct"),
                                    (80, "tuning", rows[0]["tuning"]), (81, "tuning", None)):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, latency=True)
        rows[41]["tuning"]["single_p95_ns"][0] += 1
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "algorithm changed"):
            replay_pairs.summarize(rows, latency=True)


def split_k_rows(offered=True, selected=True, ns=1000):
    rows = latency_rows()[-40:]
    for row in rows:
        candidate = row["tune_latency"]
        index = 1 if candidate and offered else None
        use_split = index is not None and selected
        tails = [1200, 1100 if use_split else 1300]
        workspace = [0, 8 << 20 if index is not None else 0]
        report = dict(count=2, ids=[20, 20], selected=int(use_split), workspace_bytes=workspace,
                      median_ns=[1000, 1050], single_p95_ns=tails, window_p95_ns=[[t]*3 for t in tails],
                      split_k_index=index)
        row.update(comparison="split_k", queued_replay=False, split_k_enabled=candidate, tune_latency=True,
                   tuning=report, algorithm_id=20, workspace_bytes=workspace[report["selected"]])
        if candidate:
            row["wall_ns"] = [ns] * 1000
    return rows


class SplitKPairs(unittest.TestCase):
    def test_selection_count_and_only_actual_split_k_wins(self):
        # Only the two fallback runs improve. Both still contribute timings.
        rows = split_k_rows(ns=3000)
        more = [split_k_rows(offered=False), split_k_rows(selected=False, ns=1500)]
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows, split_k=True, additional=more)
        self.assertIn("offered in 2/3 processes, selected in 1/3", text.getvalue())
        self.assertIn("256x2048 | resident | median | 2.000 1.500 | 2.000 1.000 | 0/20", text.getvalue())
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(more[0], split_k=True)
        self.assertIn("selected in 0/1", text.getvalue())
        self.assertIn("| n/a |", text.getvalue())

    def test_reject_inconsistent_controls_or_missing_split_k_evidence(self):
        rows = split_k_rows()
        for index, field, value in ((0, "replay", False), (1, "queued_replay", True), (0, "tune_latency", False),
                                    (0, "split_k_enabled", True), (2, "split_k_enabled", False),
                                    (1, "algorithm_id", 17), (1, "comparison", "latency")):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, split_k=True)
        for index, value in ((0, 1), (1, True), (1, 2), (1, 0)):
            altered = rows.copy()
            altered[index] = rows[index] | {"tuning": rows[index]["tuning"] | {"split_k_index": value}}
            with self.subTest(index=index, value=value), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, split_k=True)
        rows[2]["tuning"]["median_ns"][0] += 1
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "algorithm changed"):
            replay_pairs.summarize(rows, split_k=True)
        del rows[1]["tuning"]["split_k_index"]
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            replay_pairs.summarize(rows, split_k=True)


def submission_rows(ns=1000):
    rows = split_k_rows(ns=ns)
    for row in rows:
        candidate = row["split_k_enabled"]
        blocks = row["pair"] + 1
        record = dict(local_calls=1019*blocks, worker_calls=blocks, switches=blocks, slow_starts=3*blocks)
        row.update(comparison="submission", tuning=rows[1]["tuning"], workspace_bytes=8 << 20,
                   split_k_enabled=True, idle_ms=10 if row["pair"] % 4 < 2 else 0,
                   submission=record if candidate else None)
    return rows


class SubmissionPairs(unittest.TestCase):
    def test_count_final_snapshots_per_process_and_keep_all_samples(self):
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(submission_rows(), submission=True, additional=[submission_rows(3000)])
        self.assertIn("local_calls=40760 worker_calls=40 switches=40 slow_starts=120", text.getvalue())
        self.assertIn("256x2048 | resident | p95 | 2.000 3.000 | 2.000 1.000 | 20/40", text.getvalue())

    def test_reject_missing_evidence_wrong_path_and_asymmetric_idle(self):
        rows = submission_rows()
        for index, field, value in ((0, "submission", rows[1]["submission"]), (1, "submission", None),
                                    (2, "submission", rows[1]["submission"]), (1, "idle_ms", 0),
                                    (4, "idle_ms", 10), (2, "idle_ms", False), (0, "split_k_enabled", False),
                                    (1, "queued_replay", True), (0, "replay", False), (0, "tune_latency", False),
                                    (1, "comparison", "split_k")):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, submission=True)
        del rows[0]["submission"]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "missing submission"):
            replay_pairs.summarize(rows, submission=True)

    def test_require_shared_tuning_and_monotone_counters(self):
        rows = submission_rows()
        for row in rows:
            if row["submission"] is not None:
                row["tuning"] = row["tuning"] | {"median_ns": [1001, 1050]}
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "algorithm changed"):
            replay_pairs.summarize(rows, submission=True)
        rows = submission_rows()
        rows[1]["submission"]["slow_starts"] = 9
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "counter progression"):
            replay_pairs.summarize(rows, submission=True)


def tail_rows(ns=1000, offered=True, selected=True):
    rows = submission_rows(ns)
    for row in rows:
        candidate = row["submission"] is not None
        blocks = row["pair"] + 1
        workers = 4 if candidate else 1
        record = dict(local_calls=(1020-workers)*blocks, worker_calls=workers*blocks,
                      switches=blocks, slow_starts=3*blocks)
        report = row["tuning"] | dict(split_k_five_index=None)
        if candidate and offered:
            tails = [1200, 1100, 1000 if selected else 1300]
            report.update(count=3, ids=[20]*3, workspace_bytes=[0, 8 << 20, 10 << 20],
                          split_k_five_index=2, selected=2 if selected else 1,
                          median_ns=[1000, 1050, 1000], single_p95_ns=tails,
                          window_p95_ns=[[t]*3 for t in tails])
        # Only p99 reaches these slower calls. Both fallback paths lose.
        slow = 6000 if not candidate else 4000 if offered and selected else 7000
        row.update(comparison="tails", tail_tuning=candidate, tuning=report, submission=record,
                   workspace_bytes=report["workspace_bytes"][report["selected"]],
                   wall_ns=row["wall_ns"][:970] + [slow]*30)
    return rows


class TailPairs(unittest.TestCase):
    def test_pool_five_processes_and_include_both_kinds_of_fallback(self):
        more = [tail_rows(1100), tail_rows(1200), tail_rows(1300, offered=False),
                tail_rows(1400, selected=False)]
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(tail_rows(), tails=True, additional=more)
        output = text.getvalue()
        self.assertIn("Previous totals including warmups local_calls=101900 worker_calls=100 switches=100", output)
        self.assertIn("Candidate totals including warmups local_calls=101600 worker_calls=400 switches=100", output)
        self.assertIn("Five-way split-K offered in 4/5 processes, selected in 3/5", output)
        self.assertIn("resident | median | 2.000 1.200 | 2.000 1.000 | 100/100", output)
        self.assertIn("resident | p95 | 2.000 1.400 | 2.000 1.000 | 100/100", output)
        self.assertIn("resident | p99 | 6.000 7.000 | 2.000 1.000 | 60/100", output)

    def test_reject_wrong_limits_and_missing_evidence_on_either_side(self):
        rows = tail_rows()
        five = rows[1]["tuning"].copy()
        del five["split_k_five_index"]
        for index, field, value in ((0, "tail_tuning", True), (1, "tail_tuning", False),
                                    (0, "submission", None), (1, "submission", None),
                                    (0, "submission", rows[1]["submission"]),
                                    (1, "submission", rows[1]["submission"] | dict(worker_calls=5, local_calls=1015)),
                                    (0, "workspace_bytes", 10 << 20), (1, "workspace_bytes", 8 << 20),
                                    (1, "tuning", five), (4, "idle_ms", 10)):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, tails=True)
        del rows[0]["tail_tuning"]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "tail tuning policy"):
            replay_pairs.summarize(rows, tails=True)

    def test_check_cumulative_counters_and_tuning_per_side(self):
        # The second pair reverses order. Each block must still match its own previous path.
        for first, second in ((0, 3), (1, 2)):
            rows = tail_rows()
            rows[first]["submission"]["slow_starts"] = 9
            with self.subTest(first=first), redirect_stdout(StringIO()), self.assertRaisesRegex(
                    ValueError, "counter progression"):
                replay_pairs.summarize(rows, tails=True)
            rows = tail_rows()
            tuning = rows[second]["tuning"]
            tuning["median_ns"] = [1001, *tuning["median_ns"][1:]]
            with self.subTest(second=second), redirect_stdout(StringIO()), self.assertRaisesRegex(
                    ValueError, "algorithm changed"):
                replay_pairs.summarize(rows, tails=True)


def width_rows(candidate_ns=1000):
    rows = []
    for m, mode in ((1, "host"), (4, "host"), (256, "resident")):
        for index in range(40):
            pair, position = divmod(index, 2)
            candidate = (pair + position) % 2 == 1
            packed = mode == "host" or candidate
            wall = candidate_ns if candidate else 2000
            rows.append(dict(case=dict(kind="sweep", m=m, k=128, n=128), gpu={}, mode=mode,
                             warmups=20, checked=m*128, pair=pair, position=position, idle_ms=0,
                             replay=True, queued_replay=False, comparison="width128", submission=None,
                             mapped_output_bytes=m*128*4 if candidate and mode == "host" else 0,
                             dense128=packed, residual128=False, fused=True, split_k_enabled=False,
                             tune=False, tune_latency=False, tuning=None, tail_tuning=False,
                             algorithm_id=-1 if packed else 25, workspace_bytes=0 if packed else 256,
                             calls_per_sample=1, wall_ns=[wall]*970 + [wall+3000]*30, event_ns=[wall//2]*1000))
    return rows


class Width128Pairs(unittest.TestCase):
    def test_host_and_resident_pairs_keep_single_call_tails_and_alternating_order(self):
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(width_rows(), width128=True, additional=[width_rows(1500)])
        for case in ("1x128 | host", "4x128 | host", "256x128 | resident"):
            # The high tail pushes pooled wall median into the second process.
            self.assertIn(f"{case} | median | 2.000 1.500 | 1.000 0.625 | 40/40", text.getvalue())
            self.assertIn(f"{case} | p95 | 2.000 1.500 | 1.000 0.750 | 40/40", text.getvalue())
            self.assertIn(f"{case} | p99 | 5.000 4.500 | 1.000 0.750 | 40/40", text.getvalue())

    def test_require_mapped_output_only_on_host_candidates(self):
        rows = width_rows()
        for index, value in ((0, 512), (1, 2048), (2, 0), (41, 512), (42, 2048.0), (43, False),
                             (80, 131072), (81, 2048)):
            altered = rows.copy()
            altered[index] = rows[index] | dict(mapped_output_bytes=value)
            with self.subTest(index=index), redirect_stdout(StringIO()), self.assertRaisesRegex(
                    ValueError, "mapped output"):
                replay_pairs.summarize(altered, width128=True)
        for field in ("mapped_output_bytes", "idle_ms", "submission", "queued_replay", "tail_tuning", "tuning"):
            altered = rows.copy()
            altered[0] = rows[0].copy()
            del altered[0][field]
            with self.subTest(field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, width128=True)

    def test_reject_fallback_or_other_policy_changes(self):
        rows = width_rows()
        for index, field, value in ((0, "dense128", False), (1, "dense128", False), (1, "replay", False),
                                    (0, "submission", {}), (1, "idle_ms", 10), (1, "tune", True),
                                    (1, "tune_latency", True), (1, "split_k_enabled", True), (1, "fused", False),
                                    (1, "workspace_bytes", 32), (40, "comparison", "dense128"), (41, "checked", 128),
                                    (80, "dense128", True), (80, "fused", False), (81, "dense128", False),
                                    (80, "algorithm_id", -1), (81, "algorithm_id", 25), (82, "queued_replay", True),
                                    (83, "algorithm_id", 27), (83, "workspace_bytes", 512)):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, width128=True)


def queue_rows():
    rows = []
    for kind, m in (("sweep", 1), ("sweep", 4), ("sweep", 16), ("sweep", 64), ("residual", 16)):
        for index in range(40):
            pair, position = divmod(index, 2)
            candidate = (pair + position) % 2 == 1
            times = [50000 if candidate else 100000] * 20
            rows.append(dict(case=dict(kind=kind, m=m, k=128, n=128), gpu={}, mode="queued",
                             warmups=20, checked=m*128, pair=pair, position=position,
                             replay=True, queued_replay=candidate, comparison="queue",
                             dense128=True, residual128=kind == "residual", fused=True,
                             tune=False, tune_latency=False, tuning=None, algorithm_id=-1, workspace_bytes=0,
                             calls_per_sample=50, wall_ns=times, event_ns=times))
    return rows


class QueuePairs(unittest.TestCase):
    def test_per_call_statistics_for_all_packed_shapes(self):
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(queue_rows(), queue=True)
        for case in ("sweep 1", "sweep 4", "sweep 16", "sweep 64", "residual 16"):
            self.assertIn(f"{case}x128 | queued | p95 | 2.000 1.000 | 2.000 1.000 | 20/20", text.getvalue())

    def test_require_two_replays_one_queue_and_identical_kernel(self):
        rows = queue_rows()
        for index, field, value in ((0, "replay", False), (0, "queued_replay", True), (2, "queued_replay", False),
                                    (1, "dense128", False), (41, "residual128", True), (160, "residual128", False),
                                    (0, "comparison", "dense128"), (2, "fused", False), (41, "calls_per_sample", 8),
                                    (81, "workspace_bytes", 256), (122, "tune_latency", True)):
            altered = rows.copy()
            altered[index] = rows[index] | {field: value}
            with self.subTest(index=index, field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, queue=True)
        del rows[0]["queued_replay"]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "queued replay path"):
            replay_pairs.summarize(rows, queue=True)

    def test_legacy_records_cannot_hide_enabled_combining(self):
        rows = residual_rows()
        rows[81]["queued_replay"] = True
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "queued replay path"):
            replay_pairs.summarize(rows, residual128=True)
