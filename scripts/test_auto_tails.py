"""Synthetic evidence for the automatic-dispatch p95 release checks."""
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
    import auto_tails
finally:
    sys.path.pop(0)


def timing(data, batch, width, mode="auto"):
    case = dict(kind="sweep", m=batch, k=width, n=width)
    row = next(r for r in data["runs"][0]["rows"] if r["case"] == case)
    return next(r for r in row["results"] if r["mode"] == mode)


def write_matrix(path, index, small=5280, large=9680, misses=0):
    data = test_streak.matrix(index, misses)
    # Concentrate the 251 slowest calls in one worker. Each pooled p95
    # (rank 4,750 of 5,000) sees them even though no median changes.
    timing(data, 1, 512)["wall_ns"][1:252] = [small] * 251
    timing(data, 64, 128)["wall_ns"][1:252] = [large] * 251
    path.write_text(json.dumps(data), encoding="utf-8")


class AutoTails(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name) / f"{i}.json" for i in range(6)]
        self.first = self.paths[:3]
        self.files = list(map(str, self.first))
        for i, path in enumerate(self.first):
            write_matrix(path, i, misses=5)

    def test_both_limits_include_equality_and_pool_independent_shapes(self):
        with redirect_stdout(StringIO()) as out:
            auto_tails.main([*self.files, "--require-all"])
        self.assertIn("release checks 3/3", out.getvalue())
        self.assertIn("1 x 512 auto p95", out.getvalue())
        self.assertIn("64 x 128 auto p95", out.getvalue())
        self.assertIn("Pooled 15000 5.2800 within", out.getvalue())
        self.assertIn("Pooled 15000 9.6800 within", out.getvalue())
        self.assertNotIn("Event", out.getvalue())

    def test_strict_and_repeated_limits_for_each_shape(self):
        for change in (dict(small=5281), dict(large=9681)):
            with self.subTest(change=change), redirect_stdout(StringIO()):
                for i, path in enumerate(self.first):
                    write_matrix(path, i, **change if i == 2 else {})
                self.assertTrue(auto_tails.report(self.first, enforce=True))
                self.assertFalse(auto_tails.report(self.first, require_all=True))
                for i, path in enumerate(self.first[:2]):
                    write_matrix(path, i, **change)
                self.assertFalse(auto_tails.report(self.first, enforce=True))

    def test_pooled_pass_cannot_hide_confirmation_regression(self):
        for i in range(3, 6):
            write_matrix(self.paths[i], i, large=9681)
        args = [*self.files, "--confirm", *map(str, self.paths[3:])]
        with redirect_stdout(StringIO()) as out:
            auto_tails.main(args)
            self.assertIn("Combined 30000 9.6800 within", out.getvalue())
            self.assertIn("Within limit 0/3. Repeated wall regression YES", out.getvalue())
            with self.assertRaises(SystemExit) as error:
                auto_tails.main([*args, "--enforce"])
            self.assertEqual(error.exception.code, 1)

    def test_release_misses_schedule_changes_and_invalid_evidence(self):
        write_matrix(self.first[1], 1, misses=6)
        with redirect_stdout(StringIO()) as out:
            self.assertFalse(auto_tails.report(self.first, enforce=True))
            self.assertIn("release checks 2/3", out.getvalue())
        for key in ("schedule", "revision", "events", "samples", "duplicate"):
            data = json.loads(self.first[2].read_bytes())
            if key == "schedule":
                data["runs"][0]["scheduling"]["process_mask"] = 1
            elif key == "revision":
                data["metadata"]["revision"] = "b" * 40
            elif key == "events":
                timing(data, 64, 128)["event_ns"] = [1] * 1000
            elif key == "samples":
                timing(data, 1, 512)["wall_ns"].pop()
            else:
                original = json.loads(self.first[0].read_bytes())
                timing(data, 64, 128)["wall_ns"] = timing(original, 64, 128)["wall_ns"][::-1]
                # A distinct standalone measurement defeats whole-trial matching.
                timing(data, 64, 128, "cpu")["wall_ns"][0] += 1
            self.first[2].write_text(json.dumps(data), encoding="utf-8")
            with self.subTest(key=key), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as error:
                auto_tails.main(self.files)
            self.assertEqual(error.exception.code, 2)
            if key == "duplicate":
                self.assertIn("duplicate auto wall samples", err.getvalue())
            write_matrix(self.first[2], 2)
