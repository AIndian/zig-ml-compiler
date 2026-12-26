"""Offline verification of the residual kernel and latency tuning comparisons."""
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
