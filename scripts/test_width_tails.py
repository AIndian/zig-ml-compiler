"""Offline checks of the fixed width-128 latency limits."""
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
    import width_tails
finally:
    sys.path.pop(0)


def write_matrix(path, index, host=24_780, resident=47_080, misses=0):
    data = test_streak.matrix(index, misses=misses)
    for j, worker in enumerate(data["runs"]):
        for batch, mode in ((4, "host"), (256, "resident")):
            case = dict(kind="sweep", m=batch, k=128, n=128)
            row = next(r for r in worker["rows"] if r["case"] == case)
            result = next(r for r in row["results"] if r["mode"] == mode)
            result["wall_ns"] = [host if batch == 4 else 40_000] * 1000
            result["event_ns"] = [18_000] * 1000
            if batch == 256 and j == 0:
                # Rank 4,750 of 5,000 is the 251st slowest call in the matrix.
                result["wall_ns"][:251] = [resident] * 251
                result["event_ns"][:251] = [38_000] * 251
            result["wall_ns"][-1] = 20_000 + index*5 + j
    path.write_text(json.dumps(data), encoding="utf-8")


class WidthTails(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name) / f"{i}.json" for i in range(6)]
        self.files = list(map(str, self.paths[:3]))
        self.both = [*self.files, "--confirm", *map(str, self.paths[3:])]

    def test_equality_passes_and_one_miss_only_fails_strict_check(self):
        with redirect_stdout(StringIO()) as out:
            for i, path in enumerate(self.paths[:3]):
                write_matrix(path, i, misses=5)
            width_tails.main([*self.files, "--require-all"])
            self.assertIn("Run1 5000 24.7800 18.0000 within", out.getvalue())
            self.assertIn("Pooled 15000 47.0800 38.0000 within", out.getvalue())
            write_matrix(self.paths[2], 2, host=24_781)
            width_tails.main([*self.files, "--enforce"])
            with self.assertRaises(SystemExit) as error:
                width_tails.main([*self.files, "--require-all"])
            self.assertEqual(error.exception.code, 1)

    def test_confirmation_regression_is_not_hidden_by_combined_p95(self):
        with redirect_stdout(StringIO()) as out:
            for i, path in enumerate(self.paths):
                write_matrix(path, i, resident=47_081 if i >= 3 else 47_080)
            width_tails.main(self.both)
            self.assertIn("Combined 30000 47.0800", out.getvalue())
            self.assertIn("Within limit 0/3. Repeated wall regression YES", out.getvalue())
            with self.assertRaises(SystemExit) as error:
                width_tails.main([*self.both, "--enforce"])
            self.assertEqual(error.exception.code, 1)

    def test_host_regression_and_release_miss_fail_independently(self):
        with redirect_stdout(StringIO()) as out:
            for i, path in enumerate(self.paths[:3]):
                write_matrix(path, i, host=24_781)
            with self.assertRaises(SystemExit) as error:
                width_tails.main([*self.files, "--enforce"])
            self.assertEqual(error.exception.code, 1)
            write_matrix(self.paths[0], 0, misses=6)
            with self.assertRaises(SystemExit) as error:
                width_tails.main([*self.files, "--enforce"])
            self.assertEqual(error.exception.code, 1)
            self.assertIn("release checks 2/3", out.getvalue())

    def test_copied_samples_changed_revision_and_invalid_data_are_rejected(self):
        for i, path in enumerate(self.paths[:3]):
            write_matrix(path, i)
        data = json.loads(self.paths[0].read_bytes())
        for mode in ("host", "resident"):
            seen = set()
            batch = 4 if mode == "host" else 256
            width_tails.samples(data, batch, mode, seen)
            with self.assertRaisesRegex(ValueError, f"duplicate {mode}"):
                width_tails.samples(data, batch, mode, seen)
        data["metadata"]["revision"] = "b" * 40
        self.paths[2].write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "revision or environment"):
            width_tails.report(self.paths[:3])
        self.paths[0].write_text("{}", encoding="utf-8")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            width_tails.main(self.files)
        self.assertEqual(error.exception.code, 2)
