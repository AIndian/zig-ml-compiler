"""Validate the two recovery protocols without requiring CUDA on hosted CI."""
import contextlib
import copy
import io
import json
import unittest
from unittest import mock

import recovery


def legacy():
    return json.loads((recovery.ROOT / "benchmarks/v1.0-recovery.json").read_bytes())


def context_sample():
    # Synthetic event sequence, kept separate from the collected evidence.
    report = legacy()
    report.update(simulated=False, destroyed_contexts=1, injected_failures=0)
    worker = report["workers"][0]
    worker["exit_code"] = 76
    event = worker["event"]
    event["selection"] = "destroy_context"
    event["private_context"] = dict(stream_owner_verified=True, drained=True,
                                    destroy_status=0, driver_sync_status=709)
    event["diagnostic"].update(operation="cudaDeviceSynchronize", status=201)
    return report


class Recovery(unittest.TestCase):
    def verify(self, report, require=True):
        with contextlib.redirect_stdout(io.StringIO()):
            recovery.summarize(report, require)

    def test_historical_drill_requires_legacy_mode(self):
        self.verify(legacy(), require=False)
        with self.assertRaises(ValueError):
            self.verify(legacy())
        self.verify(context_sample())

    def test_missing_driver_evidence(self):
        for key, value in [("stream_owner_verified", False), ("drained", False),
                           ("destroy_status", 201), ("driver_sync_status", 0)]:
            report = context_sample()
            report["workers"][0]["event"]["private_context"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(report)

    def test_incomplete_or_inconsistent_restarts(self):
        report = context_sample()
        report["workers"].pop()
        with self.assertRaises(ValueError):
            self.verify(report)
        for index, key, value in [(0, "failed_request_isolated", False),
                                  (0, "private_context", None), (1, "backend", "cuda"),
                                  (2, "verified", False)]:
            report = context_sample()
            report["workers"][index]["event"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(report)

    def test_no_fallback_on_unexpected_failure(self):
        worker = context_sample()["workers"][0]
        for code, status in [(1, 201), (76, 700), (75, 709)]:
            event = copy.deepcopy(worker["event"])
            event["diagnostic"]["status"] = status
            result = recovery.subprocess.CompletedProcess([], code, json.dumps(event))
            with (self.subTest(code=code), mock.patch.object(recovery.subprocess, "check_output",
                  return_value="test-revision"), mock.patch.object(recovery.subprocess, "run",
                  return_value=result) as invoke):
                with self.assertRaises(ValueError):
                    recovery.collect(recovery.ROOT / "scripts/recovery.py", destroy_context=True)
                invoke.assert_called_once()
