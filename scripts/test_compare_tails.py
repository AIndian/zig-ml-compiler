"""Offline GPU tail comparisons using the same synthetic matrices as the release audit."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import test_streak
else:
    import test_streak

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import compare_tails
    import replay_pairs
finally:
    sys.path.pop(0)


class CompareTails(unittest.TestCase):
    def test_threshold_ties_and_single_outliers(self):
        before = [980, 1000, 2000]
        for percent, threshold in ((5, 1050), (10, 1100)):
            self.assertFalse(compare_tails.repeated(before, [3000, threshold, 3000], percent))
            self.assertFalse(compare_tails.repeated(before, [990, 970, 3000], percent))
            self.assertTrue(compare_tails.repeated(before, [3000, threshold + 1, 3000], percent))

    def test_queued_groups_and_automatic_calls_use_per_call_times(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as text:
            paths = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(paths):
                data = test_streak.matrix(i)
                candidate = i >= 3
                if candidate:
                    data["metadata"]["revision"] = "b" * 40
                for run in data["runs"]:
                    for row in run["rows"]:
                        modes = {r["mode"]: r for r in row["results"]}
                        if row["case"]["kind"] == "residual":
                            # Two of 20 groups change only the p95, each spans 50 launches.
                            q = modes["queued"]
                            q["wall_ns"] = [50000] * 18 + [60000 if candidate else 50000] * 2
                            q["event_ns"] = [45000 if candidate else 40000] * 20
                        # Keep the distinct first timing and change only the auto tail.
                        if candidate and row["case"]["kind"] == "sweep" and row["case"]["m"] == 1:
                            modes["auto"]["wall_ns"][-100:] = [20] * 100
                path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(compare_tails.compare(paths[:3], paths[3:]), 4)
            report = text.getvalue()
            self.assertIn("queued p95 | 1.000 | 1.200 1.200 1.200 | +20.0% | 0.800 0.900", report)
            self.assertIn("auto p95 | 0.010 | 0.020 0.020 0.020 | +100.0% | -", report)
            self.assertIn("0.010 0.020 | +100.0% | - | REVIEW", report)
            self.assertNotIn("queued median", report)

    def test_pooled_tail_can_rise_without_a_repeated_regression(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as text:
            paths = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(paths):
                data = test_streak.matrix(i)
                if i >= 3:
                    data["metadata"]["revision"] = "b" * 40
                # Two runs have a 1 µs median and a 2 µs p95. The third is
                # slow enough to set pooled p95 and shift pooled median to 2 µs.
                times = [50000]*11 + [100000]*9
                if i % 3 == 2:
                    times = [200000 if i == 2 else 300000]*20
                for run in data["runs"]:
                    row = next(r for r in run["rows"] if r["case"]["kind"] == "residual")
                    queued = next(r for r in row["results"] if r["mode"] == "queued")
                    queued.update(wall_ns=times, event_ns=[t//2 for t in times])
                path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(compare_tails.compare(paths[:3], paths[3:], show_all=True), 0)
        report = text.getvalue()
        self.assertIn("queued median | 1.000 | 1.000 1.000 6.000 | +0.0% | 0.500 0.500 | "
                      "1.000 1.000 4.000 | 2.000 2.000 | +0.0% | 1.000 1.000 | -", report)
        self.assertIn("queued p95 | 2.000 | 2.000 2.000 6.000 | +0.0% | 1.000 1.000 | "
                      "2.000 2.000 4.000 | 4.000 6.000 | +50.0% | 2.000 3.000 | -", report)

    def test_require_different_revisions_and_matching_environment(self):
        for new, reason in [(("a", "host"), "different revisions"),
                            (("b", "other"), "different environments")]:
            results = [(("a", "host", False), []), (new + (True,), [])]
            with patch.object(compare_tails, "series", side_effect=results):
                with self.assertRaisesRegex(ValueError, reason):
                    compare_tails.compare([], [])
        with self.assertRaisesRegex(ValueError, "three matrices"):
            compare_tails.series([], set())

    def test_enforcement_is_optional(self):
        command = ["compare_tails.py", "--before", "1", "2", "3", "--after", "4", "5", "6"]
        with patch.object(compare_tails, "compare", return_value=1):
            with patch.object(sys, "argv", command):
                compare_tails.main()
            with patch.object(sys, "argv", command + ["--enforce"]), self.assertRaises(SystemExit) as exit_:
                compare_tails.main()
            self.assertEqual(exit_.exception.code, 1)

    @staticmethod
    def pair_rows():
        rows = []
        for kind, m, k, mode in [("sweep", 1, 128, "queued"), ("sweep", 16, 128, "queued"),
                                 ("sweep", 64, 128, "host"), ("sweep", 64, 2048, "resident"),
                                 ("residual", 16, 128, "host"), ("residual", 16, 128, "resident")]:
            group = 50 if mode == "queued" else 1
            for i in range(40):
                pair, position = divmod(i, 2)
                replay = (pair + position) % 2 == 1
                timing = [group * (1000 if replay else 2000)] * (1000 // group)
                rows.append(dict(case=dict(kind=kind, m=m, k=k, n=k), gpu={}, mode=mode,
                                 warmups=20, checked=m*k, pair=pair, position=position,
                                 replay=replay, calls_per_sample=group, wall_ns=timing, event_ns=timing))
        return rows

    def test_alternating_pairs_keep_group_sizes_and_require_both_paths(self):
        rows = self.pair_rows()
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows)
        self.assertIn("queued | p95 | 2.000 1.000 | 2.000 1.000 | 20/20", text.getvalue())
        rows[2]["replay"] = False
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "wrong pair order"):
            replay_pairs.summarize(rows)
        with self.assertRaisesRegex(ValueError, "complete pairs"):
            replay_pairs.summarize(rows[:-1])

    def test_dense128_pairs_change_only_the_kernel_and_keep_both_graphs(self):
        rows = self.pair_rows()[:120]
        for row in rows:
            row.update(comparison="dense128", dense128=row["replay"], replay=True)
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows, dense128=True)
        self.assertIn("cuBLASLt then packed dense128", text.getvalue())
        self.assertIn("64x128 | host | median | 2.000 1.000 | 2.000 1.000 | 20/20", text.getvalue())
        for field, value in (("replay", False), ("dense128", False), ("comparison", "replay")):
            altered = rows.copy()
            altered[2] = rows[2] | {field: value}
            with self.subTest(field=field), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                replay_pairs.summarize(altered, dense128=True)
        with self.assertRaisesRegex(ValueError, "complete pairs"):
            replay_pairs.summarize(rows)

    def test_multiple_paired_processes_report_pooled_and_paired_results(self):
        rows = self.pair_rows()
        more = [row | dict(wall_ns=[v * 10 for v in row["wall_ns"]]) for row in rows]
        with redirect_stdout(StringIO()) as text:
            replay_pairs.summarize(rows, additional=[more])
        self.assertIn("queued | p95 | 20.000 10.000 | 2.000 1.000 | 40/40 | -50.0%", text.getvalue())
        with self.assertRaisesRegex(ValueError, "reused wall samples"):
            replay_pairs.summarize(rows, additional=[rows])
        more[0]["gpu"] = {"device": 42}
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "wrong case, device"):
            replay_pairs.summarize(rows, additional=[more])
