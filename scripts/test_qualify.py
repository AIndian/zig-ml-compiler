"""Check the matrix evidence rules with synthetic rows and no GPU."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import check_streak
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
    def test_submission_counters_include_each_resident_warmup(self):
        counters = dict(local_calls=1019, worker_calls=1, switches=1, slow_starts=2)
        for idx in (16, 17):
            case = qualify.CASES[idx]
            row = fixture(idx)
            row.update(tune_latency=True, submission=counters, submission_threads=2)
            with self.assertRaisesRegex(ValueError, "submission threads"):
                qualify.validate_case(row | dict(submission_threads=1), case, 0)
            row["tuning"]["single_p95_ns"] = [0, 8]
            qualify.validate_case(row, case, 0)
            for bad in (None, {}, counters | dict(extra=1), counters | dict(switches=True),
                        counters | dict(local_calls=-1, worker_calls=1021),
                        counters | dict(local_calls=0, worker_calls=1020),
                        counters | dict(worker_calls=1.0), counters | dict(worker_calls=980),
                        counters | dict(slow_starts=1), counters | dict(switches=3, slow_starts=6),
                        counters | dict(switches=0), counters | dict(switches=3),
                        counters | dict(slow_starts=1021)):
                with self.subTest(idx=idx, bad=bad), self.assertRaisesRegex(ValueError, "submission"):
                    qualify.validate_case(row | dict(submission=bad), case, 0)
            order = [r["mode"] for r in row["results"]]
            row["mode_order"] = qualify.execution_order(order, idx == 16)
            if idx == 16:
                with self.assertRaisesRegex(ValueError, "submission"):
                    qualify.validate_case(row, case, 0, balanced=True)
                row["submission"] = counters | dict(local_calls=1199)
            qualify.validate_case(row, case, 0, balanced=True)
        with self.assertRaisesRegex(ValueError, "unexpected adaptive submission"):
            qualify.validate_case(fixture(18) | dict(submission=counters, submission_threads=1), qualify.CASES[18], 0)

    def adaptive_matrix(self):
        data, _ = self.matrix()
        meta = data["metadata"]
        meta.update(adaptive_submission=True, tune_latency=True, replay=True)
        for run in data["runs"]:
            for row in run["rows"]:
                c = row["case"]
                latency = (c["m"], c["k"]) in ((256, 2048), (1024, 1024))
                row.update(tune_latency=latency, replay=True, replay_prepare_ns=1, submission=None)
                row["submission_threads"] = 2 if latency else 1
                row["decision"]["replay"] = True
                if latency:
                    row["submission"] = dict(local_calls=1020, worker_calls=0, switches=0, slow_starts=0)
                    row["tuning"]["single_p95_ns"] = [0, 8]
                elif c["kind"] != "large":
                    row["tuning"] = None
        return data

    def test_adaptive_submission_requires_consistent_records(self):
        data = self.adaptive_matrix()
        meta = data["metadata"]
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for change in (dict(adaptive_submission=1), dict(adaptive_submission=False), dict(replay=False)):
            with self.assertRaisesRegex(ValueError, "submission metadata"):
                qualify.summarize(data | dict(metadata=meta | change))
        del meta["adaptive_submission"]
        with self.assertRaisesRegex(ValueError, "inconsistent submission"):
            qualify.summarize(data)
        meta["adaptive_submission"] = True
        del data["runs"][0]["rows"][0]["submission"]
        with self.assertRaisesRegex(ValueError, "inconsistent submission"):
            qualify.summarize(data)

    def tail_matrix(self):
        data = self.adaptive_matrix()
        meta = data["metadata"]
        meta.update(tail_tuning=True, split_k=True, latency_windows=3)
        for run in data["runs"]:
            for row in run["rows"]:
                row["tail_tuning"] = row["split_k_enabled"] = row["tune_latency"]
                if row["tail_tuning"]:
                    row["submission"].update(local_calls=1016, worker_calls=4, switches=1, slow_starts=2)
                    row["tuning"].update(split_k_index=None, split_k_five_index=None,
                                         window_p95_ns=[[0, 0, 0], [8, 9, 7]])
        return data

    def test_extended_tuning_checks_partitions_workspace_and_submission(self):
        rows = self.tail_matrix()["runs"][0]["rows"]
        for idx, parts in ((14, 10), (15, 5), (17, 2)):
            case = qualify.CASES[idx]
            row = rows[idx]
            size = parts * case[1] * case[3] * 4
            row.update(tune_latency=True, extended_tuning=True, split_k_enabled=True, tail_tuning=True,
                       workspace_bytes=size, tuning=dict(count=2, selected=1, median_ns=[7, 5],
                       workspace_bytes=[0, size], split_k_index=None, split_k_five_index=None,
                       extra_split_index=1, extra_split_parts=parts, single_p95_ns=[0, 8],
                       window_p95_ns=[[0, 0, 0], [8, 9, 7]]))
            if case[0] == "sweep":
                row["decision"].update(tuned_wide=True, split_parts=parts, workspace_bytes=size)
                with self.assertRaisesRegex(ValueError, "automatic wide tuning"):
                    qualify.validate_case(row | dict(decision=row["decision"] | dict(split_parts=4)), case, 0)
                with self.assertRaisesRegex(ValueError, "submission threads"):
                    qualify.validate_case(row | dict(submission_threads=2), case, 0)
            qualify.validate_case(row, case, 0)
            for bad in (dict(extra_split_index=0), dict(extra_split_index=2), dict(extra_split_parts=4),
                        dict(extra_split_parts=True), dict(extra_split_index=None)):
                with self.assertRaisesRegex(ValueError, "extra split|extended tuning"):
                    qualify.validate_case(row | dict(tuning=row["tuning"] | bad), case, 0)
            row["workspace_bytes"] -= 1
            row["tuning"]["workspace_bytes"][1] -= 1
            with self.assertRaisesRegex(ValueError, "extra split"):
                qualify.validate_case(row, case, 0)
            row["tuning"].update(extra_split_index=None, extra_split_parts=0)
            qualify.validate_case(row, case, 0)

    def test_tail_tuning_requires_matching_metadata_and_rows(self):
        data = self.tail_matrix()
        meta = data["metadata"]
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for key, value in (("tail_tuning", 1), ("tail_tuning", False), ("adaptive_submission", False)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                qualify.summarize(data | dict(metadata=meta | {key: value}))
        for idx, value in ((16, False), (17, 1), (18, True), (0, 0)):
            row = data["runs"][0]["rows"][idx]
            with self.subTest(idx=idx), self.assertRaisesRegex(ValueError, "tail tuning policy"):
                qualify.validate_case(row | dict(tail_tuning=value), qualify.CASES[idx], 0)
        del data["runs"][0]["rows"][0]["tail_tuning"]
        with self.assertRaisesRegex(ValueError, "inconsistent tail tuning"):
            qualify.summarize(data)

    def width_matrix(self, enabled=True):
        data = self.tail_matrix()
        data["metadata"].update(width128=True, dense128=enabled, residual128=enabled, queued_replay=True)
        for run in data["runs"]:
            for row in run["rows"]:
                c = row["case"]
                residual = enabled and c["kind"] == "residual"
                packed = residual or (enabled and c["kind"] == "sweep" and c["k"] == 128)
                row.update(dense128=packed, residual128=residual, queued_replay=packed,
                           mapped_output_bytes={1: 512, 4: 2048}.get(c["m"], 0) if packed else 0)
                row["decision"]["dense128"] = packed
        return data

    def transfer_matrix(self):
        data = self.width_matrix()
        data["metadata"].update(queued_width=8, kernel_transfers=True, timed_replay=True)
        for run in data["runs"]:
            for row in run["rows"]:
                c = row["case"]
                size = 4 * c["m"] * (c["k"] + c["n"])
                row.update(queued_width=8, queued_replay=True, timed_replay=row["dense128"],
                           staged_bytes=size if size <= 4 << 20 and not row["mapped_output_bytes"] else 0,
                           registered_bytes=size if size > 4 << 20 else 0)
                if c["kind"] == "sweep":
                    row["decision"].update(kernel_transfers=row["staged_bytes"] >= 8192,
                                           pinned_bytes=size, direct_ns=3, staged_ns=2)
        return data

    def test_guard_requires_one_measurement_per_call_even_mid_recovery(self):
        row = self.transfer_matrix()["runs"][0]["rows"][4]
        case = qualify.CASES[4]
        counters = dict(local_calls=0, worker_calls=0, slow_starts=0, switches=0)
        guard = dict(local_calls=1020, slow_calls=200, trips=0, recovery_calls=0, remaining=0)
        row.update(guard_ns=26500, guard=guard, submission_threads=2, submission=counters)
        qualify.validate_case(row, case, 0)
        guard.update(local_calls=940, trips=2, recovery_calls=80, remaining=48)
        counters.update(local_calls=76, worker_calls=4, slow_starts=2, switches=1)
        qualify.validate_case(row, case, 0)
        for bad in (dict(guard_ns=37000), dict(guard=None), dict(guard=guard | dict(remaining=0)),
                    dict(guard=guard | dict(local_calls=939)), dict(guard=guard | dict(slow_calls=9)),
                    dict(guard=guard | dict(trips=True)), dict(submission_threads=1),
                    dict(submission=counters | dict(local_calls=75))):
            with self.assertRaises(ValueError):
                qualify.validate_case(row | bad, case, 0)
        short = dict(guard_ns=37000, guard=guard, timed_replay=False)
        self.assertEqual(qualify.validate_guard(short, qualify.CASES[14], 1020), (True, 80))
        with self.assertRaises(ValueError):
            qualify.validate_guard(short, qualify.CASES[16], 1020)

    def test_dedicated_stream_wait_matches_the_staged_candidate(self):
        data = self.transfer_matrix()
        data["metadata"]["stream_transfers"] = True
        for run in data["runs"]:
            for row in run["rows"]:
                if row["case"]["kind"] == "sweep":
                    row["decision"]["stream_transfers"] = row["decision"]["kernel_transfers"]
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for idx in (2, 4, 16):
            row = data["runs"][0]["rows"][idx]
            d = row["decision"]
            for invalid in (not d["stream_transfers"], int(d["stream_transfers"])):
                with self.assertRaisesRegex(ValueError, "automatic stream wait"):
                    qualify.validate_case(row | dict(decision=d | dict(stream_transfers=invalid)), qualify.CASES[idx], 0)
        del d["stream_transfers"]
        with self.assertRaisesRegex(ValueError, "automatic stream records"):
            qualify.summarize(data)

    def test_tiny_replay_and_fallback(self):
        for enabled in (True, False):
            data = self.transfer_matrix()
            data["metadata"]["tiny"] = enabled
            for run in data["runs"]:
                for row in run["rows"]:
                    row["tiny"] = enabled and row["case"]["kind"] == "tiny" and row["case"]["m"] == 3
                    if row["tiny"]:
                        row.update(timed_replay=True, workspace_bytes=0)
            with redirect_stdout(StringIO()):
                self.assertTrue(qualify.summarize(data, release=True))
            one, two = data["runs"][0]["rows"][:2]
            with self.assertRaisesRegex(ValueError, "timed replay"):
                qualify.validate_case(one | dict(timed_replay=not enabled), qualify.CASES[0], 0)
            with self.assertRaisesRegex(ValueError, "tiny dispatch"):
                qualify.validate_case(two | dict(tiny=True, timed_replay=True), qualify.CASES[1], 0)
            with self.assertRaisesRegex(ValueError, "tiny dispatch"):
                qualify.validate_case(one | dict(tiny=True, workspace_bytes=4), qualify.CASES[0], 0)
            del one["tiny"]
            with self.assertRaisesRegex(ValueError, "inconsistent tiny"):
                qualify.summarize(data)

    def test_kernel_transfers_validate_budgets_and_actual_graphs(self):
        data = self.transfer_matrix()
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        rows = data["runs"][0]["rows"]
        for idx in (0, 3, 12, 16, 17, 18):
            row = rows[idx]
            with self.assertRaisesRegex(ValueError, "timed replay"):
                qualify.validate_case(row | dict(timed_replay=not row["dense128"]), qualify.CASES[idx], 0)
            for key in ("registered_bytes", "staged_bytes"):
                with self.assertRaisesRegex(ValueError, "host transfer sizes"):
                    qualify.validate_case(row | {key: row[key] + 1}, qualify.CASES[idx], 0)
        d = rows[16]["decision"]
        for invalid in (dict(kernel_transfers=False), dict(kernel_transfers=1), dict(pinned_bytes=0)):
            with self.assertRaises(ValueError):
                qualify.validate_case(rows[16] | dict(decision=d | invalid), qualify.CASES[16], 0)
        del rows[0]["staged_bytes"], rows[0]["registered_bytes"]
        with self.assertRaisesRegex(ValueError, "host transfer records"):
            qualify.summarize(data)

    def test_captured_staging_and_paired_confirmation_follow_the_recorded_pilot(self):
        data = self.width_matrix()
        for i in (2, 6, 12):
            row = data["runs"][0]["rows"][i]
            c = row["case"]
            size = 4 * c["m"] * (c["k"] + c["n"])
            paired = size >= 8192
            row.update(queued_width=24 if row["dense128"] else 8, queued_replay=True, timed_replay=row["dense128"],
                       staged_bytes=size, registered_bytes=0, mapped_output_bytes=0, captured_completion=True)
            d = row["decision"]
            d.update(kernel_transfers=paired, pinned_bytes=size, direct_ns=3, staged_ns=2,
                     initial_cpu_ns=2, initial_direct_ns=3, initial_staged_ns=2,
                     cpu_samples=50, direct_samples=50, staged_samples=50, paired_transfers=paired)
            qualify.validate_case(row, qualify.CASES[i], 0)
            for invalid in (dict(queued_width=8 if row["dense128"] else 24), dict(captured_completion=False),
                            dict(decision=d | dict(paired_transfers=not paired))):
                with self.assertRaises(ValueError):
                    qualify.validate_case(row | invalid, qualify.CASES[i], 0)

    def test_wide_automatic_selection_checks_the_workspace_and_split(self):
        row = fixture(16)
        d = row["decision"]
        d.update(tuned_wide=True, split_parts=4, workspace_bytes=8 << 20)
        qualify.validate_case(row, qualify.CASES[16], 0)
        for invalid in (dict(tuned_wide=False), dict(split_parts=5), dict(workspace_bytes=0)):
            with self.assertRaisesRegex(ValueError, "automatic wide tuning"):
                qualify.validate_case(row | dict(decision=d | invalid), qualify.CASES[16], 0)

    def test_full_queued_replay_checks_ordinary_and_packed_records(self):
        data = self.width_matrix()
        data["metadata"]["queued_width"] = 8
        for run in data["runs"]:
            for row in run["rows"]:
                row.update(queued_width=8, queued_replay=True)
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for idx in (0, 3, 12, 18, 21):
            row = data["runs"][0]["rows"][idx]
            for override in (dict(queued_width=8.0), dict(queued_width=1), dict(queued_replay=False)):
                with self.assertRaisesRegex(ValueError, "FP32 queued replay"):
                    qualify.validate_case(row | override, qualify.CASES[idx], 0)
        del data["runs"][0]["rows"][3]["queued_width"]
        with self.assertRaisesRegex(ValueError, "inconsistent FP32 queued"):
            qualify.summarize(data)

    def test_width128_requires_consistent_batch_256_and_mapped_records(self):
        data = self.width_matrix()
        meta = data["metadata"]
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for key in ("replay", "tail_tuning", "dense128", "queued_replay", "width128"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                qualify.summarize(data | dict(metadata={k: v for k, v in meta.items() if k != key}))
        for value in (1, False, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "width128 metadata"):
                qualify.summarize(data | dict(metadata=meta | dict(width128=value)))
        rows = data["runs"][0]["rows"]
        for idx, value in ((2, 0), (3, 2048.0), (3, 512), (4, 8192), (6, -1), (8, 8192), (21, False)):
            with self.subTest(idx=idx, value=value), self.assertRaisesRegex(ValueError, "mapped output"):
                qualify.validate_case(rows[idx] | dict(mapped_output_bytes=value), qualify.CASES[idx], 0)
        with self.assertRaisesRegex(ValueError, "queued replay"):
            qualify.validate_case(rows[6] | dict(queued_replay=False), qualify.CASES[6], 0)
        rows[6]["dense128"] = rows[6]["decision"]["dense128"] = rows[6]["queued_replay"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent dense128"):
            qualify.summarize(data)
        del rows[0]["mapped_output_bytes"]
        with self.assertRaisesRegex(ValueError, "inconsistent mapped output"):
            qualify.summarize(data)

    def test_width128_fallback_and_historical_rows_do_not_map_outputs(self):
        data = self.width_matrix(enabled=False)
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        data["runs"][0]["rows"][3]["mapped_output_bytes"] = 2048
        with self.assertRaisesRegex(ValueError, "mapped output"):
            qualify.summarize(data)
        old = self.tail_matrix()
        old["runs"][0]["rows"][0]["mapped_output_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent mapped output"):
            qualify.summarize(old)

    def test_burst_handoffs_are_bounded_and_preserve_legacy_limit(self):
        for workers in range(10):
            record = dict(local_calls=1020-workers, worker_calls=workers, switches=2, slow_starts=4)
            for burst in (False, True):
                if (4 <= workers <= 8 if burst else 1 <= workers <= 2):
                    qualify.validate_submission(record, 1020, burst=burst)
                else:
                    with self.subTest(workers=workers, burst=burst), self.assertRaises(ValueError):
                        qualify.validate_submission(record, 1020, burst=burst)

    def test_completed_short_bursts_require_slow_helper_starts(self):
        # Three switches include two completed bursts and one pending.
        for workers, minimum_slow in ((2, 8), (4, 8), (5, 7), (7, 7), (8, 6)):
            record = dict(local_calls=1020-workers, worker_calls=workers, switches=3, slow_starts=minimum_slow)
            qualify.validate_submission(record, 1020, burst=True)
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                qualify.validate_submission(record | dict(slow_starts=minimum_slow-1), 1020, burst=True)

    def test_five_way_split_requires_adjacent_candidates_and_workspace_bounds(self):
        row = fixture(16)
        t = dict(count=3, selected=2, median_ns=[109, 103, 100],
                 workspace_bytes=[256, 8 << 20, 10 << 20], split_k_index=1, split_k_five_index=2,
                 single_p95_ns=[0, 110, 105], window_p95_ns=[[0]*3, [110]*3, [105]*3])
        row.update(tune_latency=True, split_k_enabled=True, tail_tuning=True, tuning=t, workspace_bytes=10 << 20)
        qualify.validate_case(row, qualify.CASES[16], 0)
        # The library can request padding above the four FP32 partials.
        padded = t | dict(workspace_bytes=[256, (8 << 20)+256, 10 << 20])
        qualify.validate_tuning(row | dict(tuning=padded), True)
        for bad in (dict(split_k_index=None), dict(split_k_index=0), dict(split_k_index=2),
                    dict(split_k_five_index=None), dict(split_k_five_index=1), dict(split_k_five_index=2.0),
                    dict(workspace_bytes=[256, (8 << 20)-1, 10 << 20]),
                    dict(workspace_bytes=[256, 8 << 20, (10 << 20)-1]),
                    dict(workspace_bytes=[(10 << 20)+1, 8 << 20, 10 << 20])):
            patched = t | bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qualify.validate_tuning(row | dict(tuning=patched, workspace_bytes=patched["workspace_bytes"][2]), True)
        with self.assertRaisesRegex(ValueError, "split-K"):
            qualify.validate_tuning(row | dict(case=fixture(17)["case"]), True)
        with self.assertRaises(ValueError):
            qualify.validate_tuning(row | dict(tail_tuning=False), True)
        t.update(split_k_index=2, split_k_five_index=None, workspace_bytes=[256, 0, 8 << 20])
        row["workspace_bytes"] = 8 << 20
        qualify.validate_tuning(row, True)
        del t["split_k_five_index"]
        with self.assertRaisesRegex(ValueError, "tail tuning evidence"):
            qualify.validate_tuning(row, True)

    def test_split_k_candidate_requires_real_workspace_and_latency_evidence(self):
        row = fixture(16)
        t = row["tuning"]
        t.update(split_k_index=1, workspace_bytes=[256, 8 << 20],
                 single_p95_ns=[0, 7], window_p95_ns=[[0, 0, 0], [7, 9, 6]])
        row.update(tune_latency=True, split_k_enabled=True, workspace_bytes=8 << 20)
        qualify.validate_case(row, qualify.CASES[16], 0)
        for bad in (dict(split_k_index=0), dict(split_k_index=True), dict(split_k_index=2),
                    dict(window_p95_ns=[[0, 0, 0], [0, 9, 7]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qualify.validate_case(row | dict(tuning=t | bad), qualify.CASES[16], 0)
        for patch in (dict(split_k_enabled=False), dict(split_k_enabled=1),
                      dict(workspace_bytes=256, tuning=t | dict(workspace_bytes=[256, 256]))):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "split-K"):
                qualify.validate_case(row | patch, qualify.CASES[16], 0)
        with self.assertRaisesRegex(ValueError, "split-K"):
            qualify.validate_tuning(row | dict(case=fixture(17)["case"]), True)
        # An explicit null records fallback. An absent field loses evidence.
        t["split_k_index"] = None
        qualify.validate_case(row, qualify.CASES[16], 0)
        del t["split_k_index"]
        with self.assertRaisesRegex(ValueError, "split-K"):
            qualify.validate_case(row, qualify.CASES[16], 0)

    def test_split_k_requires_consistent_metadata(self):
        data, _ = self.matrix()
        data["runs"][0]["rows"][0]["split_k_enabled"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent split-K"):
            qualify.summarize(data)
        data["metadata"]["split_k"] = True
        with self.assertRaisesRegex(ValueError, "split-K metadata"):
            qualify.summarize(data)

    def test_latency_selection_bounds_throughput_and_breaks_ties(self):
        for idx in (16, 17):
            row = fixture(idx)
            t = dict(count=4, selected=1, median_ns=[100, 105, 106, 105],
                     workspace_bytes=[0]*4, single_p95_ns=[150, 120, 0, 120])
            row.update(tune_latency=True, tuning=t)
            qualify.validate_case(row, qualify.CASES[idx], 0)
            for bad in (dict(selected=0), dict(selected=3), dict(single_p95_ns=[150, 120, 110, 120]),
                        dict(single_p95_ns=[150, 0, 0, 120]), dict(single_p95_ns=[120, 120, 0, 120]),
                        dict(single_p95_ns=[]), dict(workspace_bytes=[0, 0, 0, 1 << 24])):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    qualify.validate_case(row | dict(tuning=t | bad), qualify.CASES[idx], 0)
        with self.assertRaisesRegex(ValueError, "latency tuning"):
            qualify.validate_case(fixture(18) | dict(tune_latency=True), qualify.CASES[18], 0)

    def test_residual_dispatch_and_latency_policy_are_consistent(self):
        data, _ = self.matrix()
        data["metadata"].update(residual128=True, dense128=True, tune_latency=True)
        for run in data["runs"]:
            for row in run["rows"]:
                c = row["case"]
                residual = c["kind"] == "residual"
                latency = c["m"]*c["n"]*c["k"] == 2**30
                row.update(residual128=residual, tune_latency=latency)
                row["dense128"] = row["decision"]["dense128"] = residual or (
                    c["kind"] == "sweep" and c["m"] <= 64 and c["k"] == 128)
                if latency:
                    row["tuning"]["single_p95_ns"] = [0, 8]
                elif c["kind"] != "large":
                    row["tuning"] = None
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        rows = data["runs"][0]["rows"]
        data["metadata"]["latency_windows"] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent latency windows"):
            qualify.summarize(data)
        for run in data["runs"]:
            for row in run["rows"]:
                if row["tune_latency"]:
                    row["tuning"]["window_p95_ns"] = [[0, 0, 0], [80, 7, 8]]
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data, release=True))
        for invalid in ([[0, 0, 0], [7, 9, 80]], [[0, 0, 0], [8]], [[0, 5, 0], [7, 8, 80]]):
            t = rows[16]["tuning"] | dict(window_p95_ns=invalid)
            with self.assertRaisesRegex(ValueError, "invalid p95 windows"):
                qualify.validate_tuning(rows[16] | dict(tuning=t), True)
        for idx, key in [(21, "residual128"), (21, "dense128"), (16, "tune_latency"), (0, "residual128")]:
            old = rows[idx].pop(key)
            with self.subTest(idx=idx, key=key), self.assertRaises(ValueError):
                qualify.summarize(data)
            rows[idx][key] = old
        with self.assertRaisesRegex(ValueError, "residual128"):
            qualify.validate_case(rows[2] | dict(residual128=True), qualify.CASES[2], 0)

    def test_dense128_coverage_and_implementation_match(self):
        data, _ = self.matrix()
        data["metadata"]["dense128"] = True
        for run in data["runs"]:
            for row in run["rows"]:
                c = row["case"]
                enabled = c["kind"] == "sweep" and c["m"] <= 64 and c["k"] == 128
                row["dense128"] = row["decision"]["dense128"] = enabled
        with redirect_stdout(StringIO()):
            qualify.summarize(data)
        row = data["runs"][0]["rows"][2]
        row["decision"]["dense128"] = False
        with self.assertRaisesRegex(ValueError, "dense128 calibration"):
            qualify.summarize(data)
        row["dense128"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent dense128"):
            qualify.summarize(data)
        row = fixture(6)
        row["dense128"] = row["decision"]["dense128"] = True
        with self.assertRaisesRegex(ValueError, "invalid dense128"):
            qualify.validate_case(row, qualify.CASES[6], 0)

    def test_graph_setup_and_selector_must_agree(self):
        row = fixture(3)
        row.update(replay=True, replay_prepare_ns=42)
        row["decision"]["replay"] = True
        qualify.validate_case(row, qualify.CASES[3], 0)
        row["decision"]["dense128"] = True
        row.update(dense128=True, queued_replay=True)
        qualify.validate_case(row, qualify.CASES[3], 0)
        for invalid in (False, 1, None):
            with self.assertRaisesRegex(ValueError, "queued replay"):
                qualify.validate_case(row | dict(queued_replay=invalid), qualify.CASES[3], 0)
        for invalid in (dict(replay=False), dict(replay_prepare_ns=0), dict(replay_prepare_ns=True),
                        dict(decision=row["decision"] | dict(replay=False))):
            with self.assertRaisesRegex(ValueError, "graph"):
                qualify.validate_case(row | invalid, qualify.CASES[3], 0)
        del row["replay_prepare_ns"]
        with self.assertRaisesRegex(ValueError, "graph"):
            qualify.validate_case(row, qualify.CASES[3], 0)

    def test_cpu_pack_limit_excludes_bias_and_input(self):
        for index in (3, 7, 16):
            case = qualify.CASES[index]
            _, _, k, n = case
            row = fixture(index)
            size = 4 * k * n
            row["decision"]["cpu_packed_bytes"] = size if size <= 1 << 20 else 0
            qualify.validate_case(row, case, 0)
            for invalid in (False, -1, size + 4, 1 << 24):
                row["decision"]["cpu_packed_bytes"] = invalid
                with self.assertRaisesRegex(ValueError, "packed CPU"):
                    qualify.validate_case(row, case, 0)

    def test_compact_cpu_panel_limits_and_legacy_sizes(self):
        for k, n in ((128, 128), (512, 512), (512, 1024)):
            decision = dict(cpu_compact=True, cpu_packed_bytes=2*k*n)
            qualify.validate_cpu_weights(decision, k, n)
            for changes in (dict(cpu_compact=1), dict(cpu_compact=False), dict(cpu_packed_bytes=0),
                            dict(cpu_packed_bytes=4*k*n), dict(cpu_packed_bytes=float(2*k*n))):
                with self.subTest(k=k, n=n, changes=changes), self.assertRaises(ValueError):
                    qualify.validate_cpu_weights(decision | changes, k, n)
            with self.assertRaises(ValueError):
                qualify.validate_cpu_weights(dict(cpu_packed_bytes=2*k*n), k, n)
        for k, n in ((127, 128), (513, 1024), (2048, 2048)):
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                qualify.validate_cpu_weights(dict(cpu_compact=True, cpu_packed_bytes=2*k*n), k, n)
        for flag in (True, False):
            with self.assertRaises(ValueError):
                qualify.validate_cpu_weights(dict(cpu_compact=flag), 128, 128)

    def test_compact_evidence_must_match_workers_and_matrices(self):
        data = self.width_matrix()
        meta = data["metadata"]
        meta.update(revision="a"*40, os="Windows", processor="test", gpus=["test"], build=qualify.BUILD)
        for run in data["runs"]:
            for row in run["rows"]:
                row["gpu"] = dict(device=0, major=12, minor=0, driver=1, runtime=1, cublas_lt=1)
        old = check_streak.environment(data)
        meta["compact_weights"] = True
        for enabled in (False, True):
            for run in data["runs"]:
                for row in run["rows"]:
                    c = row["case"]
                    if c["kind"] == "sweep":
                        k = c["k"]
                        compact = enabled and k <= 512
                        size = (2 if compact else 4) * k * k if k <= 512 else 0
                        row["decision"].update(cpu_compact=compact, cpu_packed_bytes=size)
            with redirect_stdout(StringIO()):
                self.assertTrue(qualify.summarize(data, release=True))
            current = check_streak.environment(data)
            self.assertNotEqual(old, current)
            old = current
        decision = data["runs"][0]["rows"][2]["decision"]  # 1 x 128
        decision.update(cpu_compact=False, cpu_packed_bytes=0)
        self.assertNotEqual(old, check_streak.environment(data))
        with self.assertRaisesRegex(ValueError, "between workers"):
            qualify.summarize(data)
        del decision["cpu_compact"]
        with self.assertRaisesRegex(ValueError, "compact CPU weight records"):
            qualify.summarize(data)
        for invalid in (1, False, None):
            meta["compact_weights"] = invalid
            with self.assertRaisesRegex(ValueError, "compact_weights metadata"):
                qualify.summarize(data)
        del meta["compact_weights"]
        with self.assertRaisesRegex(ValueError, "compact CPU weight records"):
            qualify.summarize(data)

    def test_transfer_medians_and_staging_budget(self):
        for index in (2, 16):
            case = qualify.CASES[index]
            row = fixture(index)
            d = row["decision"]
            d.update(pinned_bytes=1024 if index == 2 else 0,
                     direct_ns=3 if index == 2 else 2, staged_ns=2 if index == 2 else None,
                     cpu_samples=27, direct_samples=1023, staged_samples=93 if index == 2 else 0)
            qualify.validate_case(row, case, 0)
            for invalid in (dict(pinned_bytes=7), dict(cuda_ns=4), dict(staged_ns=0),
                            dict(cpu_samples=26), dict(direct_samples=1024), dict(staged_samples=1)):
                with self.assertRaises(ValueError):
                    qualify.validate_case(row | dict(decision=d | invalid), case, 0)
            d.update(initial_cpu_ns=1, initial_direct_ns=5, initial_staged_ns=d["staged_ns"],
                     direct_samples=2047)
            qualify.validate_case(row, case, 0)
            for invalid in (dict(initial_cpu_ns=2), dict(direct_samples=2048),
                            dict(initial_direct_ns=0), dict(initial_staged_ns=0)):
                with self.assertRaises(ValueError):
                    qualify.validate_case(row | dict(decision=d | invalid), case, 0)
            del d["initial_cpu_ns"]
            with self.assertRaisesRegex(ValueError, "missing initial timing"):
                qualify.validate_case(row, case, 0)

    def test_balanced_sweep_preserves_samples_and_cannot_replace_standard_data(self):
        case = qualify.CASES[2]
        row = fixture(2)
        order = [r["mode"] for r in row["results"]]
        schedule = qualify.execution_order(order, True)
        self.assertEqual(len(schedule), 50)
        for slot in range(5):
            self.assertCountEqual(schedule[slot::5], order * 2)
        row["mode_order"] = schedule
        qualify.validate_case(row, case, 0, balanced=True)
        with self.assertRaises(ValueError):
            qualify.validate_case(row, case, 0)
        row["mode_order"][0] = order[1]
        with self.assertRaises(ValueError):
            qualify.validate_case(row, case, 0, balanced=True)
        del row["mode_order"]
        with self.assertRaises(ValueError):
            qualify.validate_case(row, case, 0, balanced=True)

    def test_dispatch_compares_both_device_choices_to_the_faster_path(self):
        results = {mode: dict(wall_ns=[ns] * 3) for mode, ns in
                   (("host", 100), ("cpu", 120), ("auto", 110))}
        for device, expected in (("cuda", 1.0), ("cpu", 1.2)):
            row = dict(decision=dict(device=device))
            self.assertEqual(qualify.dispatch_ratios(row, results), (1.1, expected))

    def matrix(self, *, balanced=False, processes=5):
        runs = []
        auto = []
        for rep in range(processes):
            rows = []
            for case in qualify.common.rotate(qualify.CASES, rep * 5):
                row = fixture(qualify.CASES.index(case))
                row.update(gpu="fixture", zig="test")
                row["results"] = qualify.common.rotate(row["results"], rep)
                order = [r["mode"] for r in row["results"]]
                row["mode_order"] = qualify.execution_order(order, balanced and case[0] == "sweep")
                if case[0] == "sweep":
                    auto.append(next(r for r in row["results"] if r["mode"] == "auto"))
                rows.append(row)
            runs.append(dict(round=rep, rows=rows, process_peak_bytes=1024,
                             scheduling=dict(platform="windows", process_mask=15,
                                             system_mask=15, priority_class=32)))
        return dict(runs=runs, metadata=dict(processes=processes, zig="test", balanced=balanced)), auto

    def test_fast_device_choice_cannot_hide_slow_auto_calls(self):
        # The historical 90% check counts measured latency, not device choice.
        data, auto = self.matrix()
        for result in auto[:7]:
            result["wall_ns"] = [12] * 1000
        auto[7]["wall_ns"] = [11] * 1000
        with redirect_stdout(StringIO()):
            self.assertTrue(qualify.summarize(data))
            auto[7]["wall_ns"] = [12] * 1000
            self.assertFalse(qualify.summarize(data))

    def test_replay_evidence_cannot_disappear_or_change_within_a_run(self):
        data, _ = self.matrix()
        data["metadata"]["replay"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent graph replay"):
            qualify.summarize(data)
        del data["metadata"]["replay"]
        data["runs"][0]["rows"][0].update(replay=True, replay_prepare_ns=100)
        with self.assertRaisesRegex(ValueError, "inconsistent graph replay"):
            qualify.summarize(data)

    def test_queued_replay_cannot_appear_on_just_one_worker(self):
        data, _ = self.matrix()
        data["runs"][0]["rows"][0]["queued_replay"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent queued replay"):
            qualify.summarize(data)

    def test_release_latency_boundary_scales_with_process_count(self):
        for processes in (5, 6):
            data, auto = self.matrix(processes=processes)
            for result in auto[:processes]:
                result["wall_ns"] = [12] * 1000
            with redirect_stdout(StringIO()):
                self.assertTrue(qualify.summarize(data, release=True))
                auto[processes]["wall_ns"] = [12] * 1000
                self.assertFalse(qualify.summarize(data, release=True))

    def test_release_requires_standard_protocol_and_normal_workers(self):
        data, _ = self.matrix()
        run = data["runs"][-1]
        run["scheduling"]["process_mask"] = 4
        with redirect_stdout(StringIO()):
            self.assertFalse(qualify.summarize(data, release=True))
            del run["scheduling"]
            self.assertFalse(qualify.summarize(data, release=True))
            self.assertTrue(qualify.summarize(data))
            balanced, _ = self.matrix(balanced=True)
            self.assertFalse(qualify.summarize(balanced, release=True))

    def test_worker_affinity_priority_and_policy(self):
        linux = dict(platform="linux", affinity=[0, 1], online=2, policy=0, nice=0)
        windows = dict(platform="windows", process_mask=3, system_mask=3, priority_class=32)
        for record in (linux, windows):
            self.assertTrue(qualify.normal_schedule(record))
            for key in record:
                self.assertFalse(qualify.normal_schedule({k: v for k, v in record.items() if k != key}))
        for change in (dict(affinity=[1]), dict(affinity=[1, 1]), dict(nice=5), dict(policy=1)):
            self.assertFalse(qualify.normal_schedule(linux | change))
        self.assertFalse(qualify.normal_schedule(windows | dict(priority_class=128)))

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
