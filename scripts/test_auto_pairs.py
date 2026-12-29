"""Synthetic checks of the cached CPU dispatch comparison."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import auto_pairs
finally:
    sys.path.pop(0)


def report(offset=0):
    rows = []
    for m, width in auto_pairs.CASES:
        for j in range(40):
            pair, position = divmod(j, 2)
            compact = bool((pair + position) % 2)
            decision = dict(cache_hit=True, reason="measured", device="cpu", cpu_ns=1500, cuda_ns=9000,
                            cpu_compact=compact, cpu_packed_bytes=width*width*(2 if compact else 4))
            base = 1000 if compact else 2000
            rows.append(dict(case=dict(kind="sweep", m=m, k=width, n=width), pair=pair, position=position,
                             checked=m*width, warmups=20, precision="fp32", optimize="fast", decision=decision,
                             wall_ns=[base]*900 + [base+500]*80 + [base+1000]*19 + [4000+offset+len(rows)]))
    return rows


class AutoPairs(unittest.TestCase):
    def test_rotation_and_combined_statistics(self):
        with redirect_stdout(StringIO()) as text:
            auto_pairs.summarize([report(), report(100)])
        self.assertIn("1x512 | p95 | 2.500 1.500 | 40/40 | -40.0%", text.getvalue())
        self.assertIn("64x128 | p99 | 3.000 2.000 | 40/40 | -33.3%", text.getvalue())

    def test_reject_incomplete_or_reused_blocks_and_bad_metadata(self):
        rows = report()
        for bad in ([rows[:-1]], [rows, rows]):
            with redirect_stdout(StringIO()), self.assertRaises(ValueError):
                auto_pairs.summarize(bad)
        for key, value in (("pair", 1), ("position", 0), ("wall_ns", [0]*1000), ("checked", 0),
                           ("warmups", 2), ("optimize", "debug"), ("precision", "fp16")):
            with self.subTest(key=key), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                auto_pairs.summarize([[rows[0], rows[1] | {key: value}, *rows[2:]]])

    def test_reject_wrong_decision_on_either_side(self):
        for i in (2, 3, 42, 43):
            for key, value in (("device", "cuda"), ("cache_hit", False), ("reason", "memory"),
                               ("cpu_packed_bytes", 0), ("cpu_compact", i % 2 == 1), ("cpu_ns", 1550)):
                rows = report()
                rows[i]["decision"][key] = value
                with self.subTest(i=i, key=key), redirect_stdout(StringIO()), self.assertRaises(ValueError):
                    auto_pairs.summarize([rows])
