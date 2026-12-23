"""Check the matrix evidence rules with synthetic rows and no GPU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import qualify
finally:
    sys.path.pop(0)


def fixture(index):
    case = qualify.CASES[index]
    kind, m, k, n = case
    results = []
    for mode in qualify.common.rotate(qualify.modes(case), index):
        group = 50 if mode == "queued" or (mode == "cpu" and m <= 3 and k < 128) else 1
        results.append(dict(mode=mode, calls_per_sample=group, checked=m*n,
                            wall_ns=[10] * (1000//group),
                            event_ns=[] if mode in ("cpu", "auto") else [8] * (1000//group)))
    return dict(case=dict(kind=kind, m=m, k=k, n=n), optimize="fast", threads=1,
                precision="fp32", warmups=20, open_ns=1, prepare_ns=1, first_host_ns=1, first_cpu_ns=1,
                explicit_device_bytes=1024, workspace_bytes=0, calibration_ns=5, results=results,
                decision=dict(device="cpu", reason="measured", cache_hit=True, cpu_ns=1, cuda_ns=2),
                tuning=dict(count=2, selected=1, median_ns=[7, 5], workspace_bytes=[1024, 0]))


class Matrix(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(set(qualify.CASES)), 22)
        for i, case in enumerate(qualify.CASES):
            qualify.validate_case(fixture(i), case, 0)

    def test_invalid_measurements(self):
        for key, value in [("wall_ns", [1]), ("event_ns", []), ("checked", 0),
                           ("calls_per_sample", 1)]:
            row = fixture(18)
            next(r for r in row["results"] if r["mode"] == "queued")[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                qualify.validate_case(row, qualify.CASES[18], 0)

    def test_wrong_decisions_and_short_runs(self):
        for index, field, key, value in [(2, "decision", "device", "cuda"),
                                         (2, "decision", "cache_hit", False),
                                         (18, "tuning", "selected", 0)]:
            row = fixture(index)
            row[field][key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                qualify.validate_case(row, qualify.CASES[index], 0)
        with self.assertRaises(ValueError):
            qualify.summarize(dict(runs=[], metadata=dict(processes=0)))
