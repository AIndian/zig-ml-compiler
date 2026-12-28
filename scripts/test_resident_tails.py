"""Offline regression diagnostics for the 256 x 2048 resident product."""
from contextlib import redirect_stderr, redirect_stdout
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


def write_matrix(path, index, p95, misses=0, slow_calls=251):
    matrix = test_streak.matrix(index, misses=misses)
    for j, worker in enumerate(matrix["runs"]):
        case = next(r for r in worker["rows"] if r["case"] == resident_tails.CASE)
        target = next(r for r in case["results"] if r["mode"] == "resident")
        target["wall_ns"] = [60_000 + index*5 + j] * 1000
        if j == 0:
            # The 251st slowest call determines matrix p95, the 51st worker p95.
            target["wall_ns"][:slow_calls] = [p95] * slow_calls
            target["event_ns"][:slow_calls] = [50_000] * slow_calls
    path.write_text(json.dumps(matrix), encoding="utf-8")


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
                write_matrix(path, i, 69_080 if i == 0 else 70_000, misses=6 if i == 2 else 0)
            resident_tails.main(list(map(str, files)))
            self.assertIn("release checks 2/3", out.getvalue())
            self.assertIn("Run1 5000 69.080", out.getvalue())
            self.assertIn("Run2 5000 70.000", out.getvalue())
            self.assertIn("Pooled 15000 69.080", out.getvalue())
            self.assertIn("Repeated wall p95 regression NO", out.getvalue())
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                resident_tails.report([files[0]] * 3)

    def test_strict_confirmation_rejects_equality_despite_a_fast_combined_p95(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(files):
                write_matrix(path, i, 69_080 if i == 5 else 69_079)
            args = ["--require-below-limit", *map(str, files[:3]), "--confirm", *map(str, files[3:])]
            with self.assertRaises(SystemExit) as error:
                resident_tails.main(args)
            self.assertEqual(error.exception.code, 1)
            self.assertIn("release checks 6/6", out.getvalue())
            self.assertIn("Combined 30000 69.079", out.getvalue())
            self.assertIn("strictly below 69.080 us 5/6", out.getvalue())
            self.assertEqual(out.getvalue().count("Repeated wall p95 regression NO"), 2)

    def test_strict_mode_requires_independent_release_passes_and_valid_evidence(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(3)]
            for i, path in enumerate(files):
                write_matrix(path, i, 69_079, misses=5)
            args = ["--require-below-limit", *map(str, files)]
            resident_tails.main(args)
            self.assertIn("strictly below 69.080 us 3/3", out.getvalue())
            write_matrix(files[2], 2, 69_079, misses=6)
            with self.assertRaises(SystemExit) as error:
                resident_tails.main(args)
            self.assertEqual(error.exception.code, 1)
            self.assertIn("release checks 2/3", out.getvalue())
            files[2].write_text("{}", encoding="utf-8")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                resident_tails.main(args)
            self.assertEqual(error.exception.code, 2)

    def test_worker_gate_catches_a_single_miss_hidden_by_matrix_p95(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(files):
                write_matrix(path, i, 69_079, slow_calls=51)
            args = [*map(str, files[:3]), "--confirm", *map(str, files[3:])]
            resident_tails.main([*args, "--require-workers"])
            self.assertIn("Worker wall p95 strictly below 69.080 us 30/30", out.getvalue())
            write_matrix(files[-1], 5, 69_080, slow_calls=51)
            resident_tails.main([*args, "--require-below-limit"])
            with self.assertRaises(SystemExit) as error:
                resident_tails.main([*args, "--require-workers"])
            self.assertEqual(error.exception.code, 1)
            self.assertIn("Matrix wall p95 strictly below 69.080 us 6/6", out.getvalue())
            self.assertIn("Worker wall p95 strictly below 69.080 us 29/30", out.getvalue())

    def test_p99_gate_pools_all_calls_and_uses_an_exclusive_bound(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(6)]
            for i, path in enumerate(files):
                write_matrix(path, i, 247_200 if i == 0 else 69_079)
            # 251 slow calls exceed 1% of 15,000 but stay below 1% of 30,000.
            first = [*map(str, files[:3]), "--max-pooled-p99-ns", "247200"]
            with self.assertRaises(SystemExit) as error:
                resident_tails.main(first)
            self.assertEqual(error.exception.code, 1)
            self.assertIn("Combined wall p99 247.200 us (247200 ns)", out.getvalue())
            resident_tails.main([*first, "--confirm", *map(str, files[3:])])
            self.assertIn("Combined wall p99 69.079 us (69079 ns)", out.getvalue())
            # Change the confirmation only. Now 301 slow calls exceed 1% overall.
            write_matrix(files[-1], 5, 247_201, slow_calls=50)
            with self.assertRaises(SystemExit) as error:
                resident_tails.main([*first, "--confirm", *map(str, files[3:])])
            self.assertEqual(error.exception.code, 1)

    def test_worker_gate_includes_release_checks_and_p99_can_be_used_independently(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(3)]
            for i, path in enumerate(files):
                write_matrix(path, i, 69_079, misses=6 if i == 1 else 0)
            args = [*map(str, files), "--max-pooled-p99-ns", "69080"]
            resident_tails.main(args)
            self.assertIn("release checks 2/3", out.getvalue())
            self.assertIn("Worker wall p95 strictly below 69.080 us 15/15", out.getvalue())
            with self.assertRaises(SystemExit) as error:
                resident_tails.main([*args, "--require-workers"])
            self.assertEqual(error.exception.code, 1)

    def test_p99_limit_must_be_a_positive_integer(self):
        for value in ["0", "-1", "12.5"]:
            with self.subTest(value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                resident_tails.main(["a", "b", "c", "--max-pooled-p99-ns", value])
            self.assertEqual(error.exception.code, 2)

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
