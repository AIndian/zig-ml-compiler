"""Offline regression diagnostics for the 256 x 2048 resident product."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import test_streak
else:
    import test_streak

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import resident_tails
finally:
    sys.path.pop(0)


class ResidentTails(unittest.TestCase):
    def test_exact_limit_pairwise_gaps_and_process_boundaries(self):
        row = resident_tails.describe([
            [(70_000, 70_000), (69_080, 50_000), (90_000, 55_000), (70_000, 69_080)],
            [(75_000, 65_000), (95_000, 93_000)],
        ])
        self.assertEqual(row, dict(calls=6, wall=95_000, event=93_000, gap=35_000,
                                   slow=5, both=2, longest=2))

    def test_aggregate_percentiles_and_repeat_rule_use_different_populations(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(3)]
            for i, path in enumerate(files):
                matrix = test_streak.matrix(i, misses=6 if i == 2 else 0)
                for j, worker in enumerate(matrix["runs"]):
                    case = next(r for r in worker["rows"] if r["case"] == resident_tails.CASE)
                    target = next(r for r in case["results"] if r["mode"] == "resident")
                    target["wall_ns"] = [60_000 + i*5 + j] * 1000
                    if j == 0:
                        target["wall_ns"][:251] = [69_080 if i == 0 else 70_000] * 251
                        target["event_ns"][:251] = [50_000] * 251
                path.write_text(json.dumps(matrix), encoding="utf-8")
            resident_tails.report(files)
            self.assertIn("release checks 2/3", out.getvalue())
            self.assertIn("Run1 5000 69.080", out.getvalue())
            self.assertIn("Run2 5000 70.000", out.getvalue())
            self.assertIn("Pooled 15000 69.080", out.getvalue())
            self.assertIn("Repeated wall p95 regression NO", out.getvalue())
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                resident_tails.report([files[0]] * 3)

    def test_reject_reused_resident_timings_despite_distinct_auto_samples(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text(json.dumps(test_streak.matrix(0)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate resident"):
                resident_tails.report([path] * 3)

    def test_confirmation_reports_both_series_and_rejects_cross_series_duplicates(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(files):
                data = test_streak.matrix(i)
                for j, worker in enumerate(data["runs"]):
                    row = next(r for r in worker["rows"] if r["case"] == resident_tails.CASE)
                    result = next(v for v in row["results"] if v["mode"] == "resident")
                    result["wall_ns"] = [(80_000 if i < 3 else 52_000) + i*5 + j] * 1000
                path.write_text(json.dumps(data), encoding="utf-8")
            resident_tails.report(files[:3], files[3:])
            self.assertIn("Repeated wall p95 regression YES", out.getvalue())
            self.assertIn("Repeated wall p95 regression NO", out.getvalue())
            self.assertIn("Combined 30000 80.013", out.getvalue())
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                resident_tails.report(files[:3], files[:3])
