"""Check individual FORTY limits and historical three-run flags independently."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import review_seven as review
finally:
    sys.path.pop(0)


class ReviewSeven(unittest.TestCase):
    def setUp(self):
        self.env = ("a" * 40, "host", "policy")
        keys = [(("sweep", m, 128, 128), "resident", 1) for m in (1, 4, 16, 64, 256)]
        keys.append((("large", 1024, 1024, 1024), "direct", 1))
        self.queued = (("tiny", 3, 5, 7), "queued", 50)
        self.resident = keys[0]
        targets = {(key, "p95") for key in keys} | {(self.resident, "median")}
        original = targets - {(keys[4], "p95"), (keys[5], "p95")}

        def matrix(mid, tail):
            return {(key, "wall_ns"): dict(median=mid * key[2], p95=tail * key[2])
                    for key in [*keys, self.queued]}

        baseline = [matrix(900, 1900), matrix(1000, 2000), matrix(1300, 2300)]
        self.references = self.env, baseline, original, targets
        self.runs = [matrix(1050, 2200) for _ in range(3)]

    def check(self, perfect=True, env=None, revision=None):
        candidate = (env or self.env), self.runs, {}, perfect
        with patch.object(review, "references", return_value=self.references), \
                patch.object(review.latency, "series", return_value=candidate), redirect_stdout(StringIO()) as output:
            ok = review.review([], revision)
        return ok, output.getvalue()

    def test_pinned_history_reproduces_the_seven(self):
        with redirect_stdout(StringIO()):
            _, _, original, targets = review.references(set())
        self.assertEqual(len(targets & original), 5)
        self.assertEqual(targets - original, {
            ((("tiny", 3, 5, 7), "resident", 1), "p95"),
            ((("large", 1024, 1024, 1024), "direct", 1), "p95"),
        })

    def test_paired_diagnostics_use_strict_limits_and_worker_local_intervals(self):
        result = dict(wall_ns=[40001, 40000, 50000, 40000, 40000, 40000, 60000],
                      event_ns=[40000, 20000, 38000, 40000, 40000, 40000, 41000])
        self.assertEqual(review.block_counts(result, 40000 * 100), (7, 3, 1, 1, 1, 2, 0))
        # With 20 observations one exceedance still puts p95 at the limit.
        clean = dict(wall_ns=[40001] + [40000] * 19, event_ns=[40001] * 20)
        self.assertEqual(review.block_counts(clean, 40000 * 100), (20, 1, 1, 0, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "paired GPU"):
            review.block_counts(clean | dict(event_ns=[1]), 40000 * 100)
        with self.assertRaisesRegex(ValueError, "paired GPU"):
            review.block_counts(dict(wall_ns=[], event_ns=[]), 40000 * 100)

    def test_threshold_ties_and_one_miss(self):
        self.assertTrue(self.check(revision=self.env[0])[0])
        self.runs[1][self.resident, "wall_ns"]["median"] += 1
        ok, output = self.check()
        self.assertFalse(ok)
        self.assertIn("median | 1.0500 | 1.0500 1.0510 1.0500 | 2/3", output)
        self.assertIn("all runs 6/7. Repeated flags cleared 7/7", output)

    def test_persistent_and_new_flags_use_original_limits(self):
        for run in self.runs:
            run[self.resident, "wall_ns"]["p95"] += 1
            run[self.queued, "wall_ns"]["median"] += 50
        ok, output = self.check()
        self.assertFalse(ok)
        self.assertIn("remaining 1, new 1, total 2", output)
        self.assertIn("New tiny 3x5x7 queued median | 1.0500 | 1.0510 1.0510 1.0510 | 0/3", output)
        for run in self.runs:
            run[self.resident, "wall_ns"]["p95"] -= 1
        self.assertFalse(self.check()[0])  # New flag alone blocks release.
        self.runs[2][self.queued, "wall_ns"]["median"] -= 50
        self.assertTrue(self.check()[0])  # Outside the seven, flag only repeated misses.

    def test_perfect_score_and_environment(self):
        self.assertFalse(self.check(perfect=False)[0])
        with self.assertRaisesRegex(ValueError, "different environments"):
            self.check(env=("b" * 40, "other host", "policy"))
        with self.assertRaisesRegex(ValueError, "unexpected checkout revision"):
            self.check(revision="b" * 40)

    def test_changed_reference_is_invalid_even_without_enforcement(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as error:
            path = Path(tmp) / "changed.json"
            path.write_bytes(b"{}")
            with patch.object(review, "WIDE", {path: next(iter(review.WIDE.values()))}), \
                    self.assertRaises(SystemExit) as exc:
                review.main(["1", "2", "3"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("changed reference file", error.getvalue())

    def test_enforcement(self):
        with patch.object(review, "review", return_value=False):
            review.main(["1", "2", "3"])
            with self.assertRaises(SystemExit) as exc:
                review.main(["1", "2", "3", "--enforce"])
            self.assertEqual(exc.exception.code, 1)
