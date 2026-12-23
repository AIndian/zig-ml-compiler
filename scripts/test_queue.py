"""Check that a 20-group GPU smoke benchmark cannot pass as a long queue sample."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import cuda_collect
finally:
    sys.path.pop(0)


def fixture():
    rows = []
    for m, k, n in cuda_collect.SHAPES:
        weights = 4 * (k*n + n)
        buffers = 4 * m * (k + n)
        result = dict(mode="queued", calls_per_sample=50, samples_ns=[1] * 1000,
                      events_ns=[1] * 1000, verified_elements=m*n,
                      checksum=cuda_collect.checksum(m, k, n))
        rows.append(dict(shape=[m, k, n], threads=1, warmups=20, optimize="fast",
                         precision="f32", host_memory="pageable", seed=0, workspace_bytes=0,
                         weights_bytes=weights, request_bytes=buffers,
                         host_tensor_bytes=weights + buffers, results=[result]))
    return rows


class QueueSamples(unittest.TestCase):
    def test_long_queue(self):
        rows = fixture()
        cuda_collect.validate(rows, 0, queue_only=True)
        with self.assertRaises(ValueError):
            cuda_collect.validate(rows, 0)

    def test_wrong_count_or_result(self):
        for field, value in [("samples_ns", [1]*20), ("events_ns", [1]*999),
                             ("calls_per_sample", 1), ("verified_elements", 0),
                             ("mode", "resident")]:
            rows = fixture()
            rows[0]["results"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                cuda_collect.validate(rows, 0, queue_only=True)
