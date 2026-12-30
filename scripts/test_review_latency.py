"""Offline checks for retaining the original AUTO95 reference and 75/75 goal."""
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
    import review_latency as review
finally:
    sys.path.pop(0)


class ReviewLatency(unittest.TestCase):
    @staticmethod
    def matrix(index, misses=0):
        data = test_streak.matrix(index, misses)
        # Distinct GPU samples without moving the median or p95.
        tag = (index + 1) * 1000
        for worker in data["runs"]:
            for row in worker["rows"]:
                for result in row["results"]:
                    if result["event_ns"]:
                        result["wall_ns"][0] = tag
                        tag += 1
        return data

    def test_one_miss_keeps_release_pass_but_fails_perfect_score(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as text:
            paths = [Path(tmp) / f"{i}.json" for i in range(3)]
            for i, path in enumerate(paths):
                path.write_text(json.dumps(self.matrix(i, int(i == 1))), encoding="utf-8")
            self.assertFalse(review.series(paths, set())[3])
            self.assertIn("1.json 74/75 release PASS", text.getvalue())
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                review.series([paths[0]] * 3, set())
            bad = self.matrix(0)
            bad["runs"][0]["scheduling"]["priority_class"] = 128
            paths[0].write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "restricted scheduling"):
                review.series(paths, set())

    def test_reordered_gpu_copy_rejected_despite_different_dispatch_trials(self):
        def queued(data):
            return next(r for r in data["runs"][0]["rows"][0]["results"] if r["mode"] == "queued")

        seen = set()
        first = self.matrix(0)
        self.assertEqual(review.score(first, seen), 75)
        second = self.matrix(1)
        queued(second)["wall_ns"] = queued(first)["wall_ns"][::-1]
        with self.assertRaisesRegex(ValueError, "duplicate queued"):
            review.score(second, seen)

    @staticmethod
    def series(revision, queued, auto, perfect=True):
        # Twenty workloads with per-group wall and device times for 50 calls.
        metrics = {}
        for i in range(20):
            key = (("sweep", i + 1, 128, 128), "queued", 50)
            metrics[key, "wall_ns"] = dict(median=queued[i][0], p95=queued[i][1])
            metrics[key, "event_ns"] = dict(median=35000, p95=40000)
        metrics[(("sweep", 1, 128, 128), "auto", 1), "wall_ns"] = dict(median=1000, p95=auto)
        return (revision, "host", "policy"), [metrics] * 3, metrics, perfect

    def test_remaining_and_new_flags_use_the_same_fixed_baseline(self):
        base = self.series("0a754552c8eda623d07c3285078e4427e16a830c", [(50000, 50000)] * 20, 1000)
        old = self.series("48e5fe589c3319e5513ee342e0bc06c1dae34ab4", [(60000, 60000)] * 20, 1000)
        changed = self.series("c" * 40, [(52500, 60000)] + [(52500, 55000)] * 19, 1200)
        with patch.object(review, "series", side_effect=[base, old, changed]), redirect_stdout(StringIO()) as out:
            self.assertFalse(review.review([]))
        self.assertIn("remaining sweep 1x128x128 queued p95 | 1.000 | 1.200 1.200 1.200 | "
                      "1.000 1.200 | 0.800 0.800", out.getvalue())
        self.assertIn("new sweep 1x128x128 auto p95", out.getvalue())
        self.assertIn("cleared 39/40, remaining 1/40, new 1", out.getvalue())
        tied = self.series("c" * 40, [(52500, 55000)] * 20, 1100)
        with patch.object(review, "series", side_effect=[base, old, tied]), redirect_stdout(StringIO()):
            self.assertTrue(review.review([]))

    def test_changed_reference_rejected_before_scoring(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / review.BASE[0].name
            path.write_bytes(b"{}")
            with patch.dict(review.REFERENCES, {path: review.REFERENCES[review.BASE[0]]}):
                with self.assertRaisesRegex(ValueError, "changed reference file"):
                    review.series([path] * 3, set())

    def test_enforce_is_opt_in(self):
        with patch.object(review, "review", return_value=False):
            review.main(["1", "2", "3"])
            with self.assertRaises(SystemExit) as exc:
                review.main(["1", "2", "3", "--enforce"])
            self.assertEqual(exc.exception.code, 1)
