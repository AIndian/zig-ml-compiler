"""Synthetic supervisor records test evidence validation without a GPU."""
import json
from pathlib import Path
import tempfile
import unittest

import soak


def sample(cases=soak.SHAPES):
    yield dict(event="start", seconds=3, interval=2, revision="test", worker_sha256="fixture")
    memory = dict(host_bytes=100, device_bytes=200, peak_rss=400)
    shapes = [dict(m=m, k=k, n=n, residual=r) for m, k, n, r in cases]
    yield dict(event="ready", seconds=3, interval=2, shapes=shapes, cpu_per_round=1,
               cuda_per_round=2, warmups=20, selection="explicit", precision="fp32",
               limit_per_backend=soak.LIMIT, **memory)
    for t in (2, 3):
        totals = [dict(rounds=t, checked=t*m*n*3, cpu_ns=t, cuda_event_ns=t,
                       concurrent_wall_ns=t) for m, _, n, _ in cases]
        counts = dict(rounds=t*len(cases), checked=sum(x["checked"] for x in totals), elapsed_ns=t*10**9)
        yield dict(event="progress", totals=totals, **counts, **memory)
    yield dict(event="complete", error_name=None, host_outstanding_bytes=0, device_outstanding_bytes=0,
               fallbacks=0, device_allocations=1, pinned_allocations=1, peak_rss=400, **counts)
    yield dict(event="exit", code=0, duration_ns=4*10**9, peak_rss=400, worker_sha256="fixture")


class Evidence(unittest.TestCase):
    def verify(self, rows, day=False):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "evidence.jsonl"
            file.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return soak.verify(file, day)

    def test_short_run_never_qualifies(self):
        result = self.verify(sample())
        self.assertFalse(result["full_day"])
        self.assertEqual(result["gpu_requests"], 30)
        with self.assertRaises(ValueError):
            self.verify(sample(), day=True)

    def test_incomplete(self):
        rows = list(sample())
        for i in range(2, len(rows)):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.verify(rows[:i] + rows[i+1:])

    def test_replay_must_be_present_on_every_shape_at_every_checkpoint(self):
        rows = list(sample())
        self.assertEqual(self.verify(rows)["replay_requests"], 0)
        rows[0]["replay"] = True
        with self.assertRaisesRegex(ValueError, "policy"):
            self.verify(rows)
        rows[1]["replay_per_round"] = 1
        for row in rows[2:4]:
            for t in row["totals"]:
                t["replays"] = t["rounds"]
        self.assertEqual(self.verify(rows)["replay_requests"], 15)
        rows[2]["totals"][-1]["replays"] -= 1
        with self.assertRaisesRegex(ValueError, "one CUDA replay"):
            self.verify(rows)
        del rows[0]["replay"], rows[1]["replay_per_round"]
        with self.assertRaisesRegex(ValueError, "missing CUDA replay policy"):
            self.verify(rows)

    def packed_sample(self):
        rows = list(sample(soak.SHAPES + soak.DENSE128))
        rows[0].update(replay=True, dense128=True)
        rows[1].update(replay_per_round=1, dense128=[False]*5 + [True]*3)
        for row in rows[2:4]:
            for t in row["totals"]:
                t["replays"] = t["rounds"]
        return rows

    def test_dense128_worker_must_use_the_packed_path_on_all_three_batches(self):
        rows = self.packed_sample()
        result = self.verify(rows)
        self.assertEqual(result["dense128_requests"], 18)
        self.assertEqual(result["residual128_requests"], 0)
        rows[1]["dense128"][-1] = False
        with self.assertRaisesRegex(ValueError, "dense128 coverage"):
            self.verify(rows)

    def test_residual128_is_a_subset_of_packed_requests(self):
        rows = self.packed_sample()
        rows[0]["residual128"] = True
        rows[1]["dense128"][2] = True
        with self.assertRaisesRegex(ValueError, "residual128 coverage"):
            self.verify(rows)
        rows[1]["residual128"] = [False, False, True] + [False]*5
        result = self.verify(rows)
        self.assertEqual(result["dense128_requests"], 24)
        self.assertEqual(result["residual128_requests"], 6)
        for key, index, value in (("dense128", 2, False), ("residual128", 2, False),
                                  ("residual128", 3, True), ("residual128", 2, 1)):
            with self.subTest(key=key, index=index, value=value):
                old = rows[1][key][index]
                rows[1][key][index] = value
                with self.assertRaisesRegex(ValueError, f"{key} coverage"):
                    self.verify(rows)
                rows[1][key][index] = old
        rows[0]["residual128"] = 1
        with self.assertRaisesRegex(ValueError, "invalid residual128 metadata"):
            self.verify(rows)
        del rows[0]["residual128"]
        rows[1]["dense128"][2] = False
        with self.assertRaisesRegex(ValueError, "unexpected residual128 metadata"):
            self.verify(rows)

    def test_integrity(self):
        for index, field, value in [
            (1, "selection", "auto"), (2, "elapsed_ns", 1), (3, "rounds", 10),
            (2, "host_bytes", 101), (3, "device_bytes", 201), (3, "checked", 10),
            (4, "fallbacks", 1), (4, "device_outstanding_bytes", 4),
            (4, "host_outstanding_bytes", 1), (4, "error_name", "CudaMismatch"),
            (5, "code", 1), (5, "duration_ns", 10**9), (5, "worker_sha256", "changed"),
            (5, "peak_rss", 401 + soak.RSS_GROWTH),
        ]:
            rows = list(sample())
            rows[index][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(rows)
