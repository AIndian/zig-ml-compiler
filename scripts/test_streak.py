"""Repeatability checks on synthetic five-process matrices."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import test_qualify
else:
    import test_qualify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import check_streak
finally:
    sys.path.pop(0)


def matrix(index, misses=0):
    data, auto = test_qualify.Matrix().matrix()
    data["metadata"].update(revision="a" * 40, os="Windows", processor="synthetic",
                            gpus=["synthetic GPU"], build=check_streak.qualify.BUILD)
    for run in data["runs"]:
        for row in run["rows"]:
            row["gpu"] = dict(device=0, major=12, minor=0, driver=1, runtime=1, cublas_lt=1)
    for i, result in enumerate(auto):
        if i < misses:
            result["wall_ns"] = [12] * 1000
        # Make each trial distinct without changing its median.
        result["wall_ns"][0] = 1000 * index + i + 1
    return data


class Streak(unittest.TestCase):
    def test_every_repeat_must_pass_including_a_fourth_run(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            files = [Path(tmp) / f"{i}.json" for i in range(4)]
            for i, misses in enumerate((0, 5, 0, 6)):
                files[i].write_text(json.dumps(matrix(i, misses)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least three"):
                check_streak.audit(files[:2])
            self.assertTrue(check_streak.audit(files[:3], "a" * 40))
            # Together they pass 289/300, but the fourth only passes 69/75.
            self.assertFalse(check_streak.audit(files))
            self.assertIn("Independent release checks 3/4", out.getvalue())
            with self.assertRaisesRegex(ValueError, "unexpected checkout"):
                check_streak.audit(files, "b" * 40)

    def test_copied_timings_rejected_even_with_new_metadata(self):
        data = matrix(0)
        seen = set()
        check_streak.check_samples(data, seen)
        self.assertEqual(len(seen), 75)
        data["metadata"]["build_ns"] = 999
        data["runs"][0]["process_peak_bytes"] = 2048
        for worker in data["runs"]:
            for row in worker["rows"]:
                for result in row["results"]:
                    result["wall_ns"].reverse()
        with self.assertRaisesRegex(ValueError, "duplicate trial"):
            check_streak.check_samples(data, seen)

    def test_changed_revision_or_host_does_not_match(self):
        data = matrix(0)
        expected = check_streak.environment(data)
        for change in (dict(revision="b" * 40), dict(processor="other"), dict(gpus=["other"]), dict(replay=True),
                        dict(zig="other"), dict(os="other"), dict(dense128=True)):
            changed = data | dict(metadata=data["metadata"] | change)
            self.assertNotEqual(check_streak.environment(changed), expected)

    def test_invalid_protocol_and_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            json.loads('{"wall_ns": [12], "wall_ns": [10]}', object_pairs_hook=check_streak.unique_fields)
        data = matrix(0)
        for change in (dict(revision=""), dict(processes=6), dict(balanced=True),
                       dict(build=[]), dict(gpus=[])):
            with self.assertRaises(ValueError):
                check_streak.environment(data | dict(metadata=data["metadata"] | change))
        del data["runs"][1]["rows"][0]["mode_order"]
        with self.assertRaisesRegex(ValueError, "missing timing order"):
            check_streak.environment(data)
        data["runs"][0]["scheduling"]["process_mask"] = 1
        with self.assertRaisesRegex(ValueError, "restricted scheduling"):
            check_streak.environment(data)
