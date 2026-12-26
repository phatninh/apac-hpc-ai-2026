"""Deterministic tests for the standalone preparation analysis."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from .analysis import analyze, _analyze_hybrid, _analyze_loads, _analyze_reservation

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"


def _read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: pathlib.Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class PreparationAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = analyze(DATA_DIR)

    def _mutate(self, filename, message, mutation):
        # Only replace the modified JSON payload, not the input directory or parser.
        original = _read_json(DATA_DIR / filename)
        mutation(original)
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp)
            _write_json(target / filename, original)
            sidecar = DATA_DIR / filename.replace(".json", "_arrays.json.gz")
            if sidecar.exists():
                (target / sidecar.name).write_bytes(sidecar.read_bytes())
            reader = {
                "hybrid.json": _analyze_hybrid,
                "loads.json": _analyze_loads,
                "reservation.json": _analyze_reservation,
            }[filename]
            with self.assertRaisesRegex(ValueError, message):
                reader(target)

    def _close(self, actual: float, expected: float) -> None:
        self.assertAlmostEqual(actual, expected, delta=max(abs(expected) * 1e-12, 1e-12))

    def test_counts_and_finite_json(self) -> None:
        self.assertEqual(set(self.result), {"dataset", "loads", "reservation", "hybrid"})
        self.assertEqual(
            self.result["dataset"],
            {
                "load_count": 29,
                "closed_loop_load_count": 14,
                "offered_rate_load_count": 6,
                "prefix_load_count": 9,
                "reservation_run_count": 6,
                "reservation_pair_count": 3,
                "reservation_request_count": 960,
                "hybrid_run_count": 6,
                "hybrid_pair_count": 3,
                "hybrid_sample_count": 90,
                "hybrid_prompt_length_count": 5,
            },
        )
        encoded = json.dumps(self.result, allow_nan=False)
        self.assertNotIn("NaN", encoded)
        self.assertNotIn("Infinity", encoded)

        def check(value) -> None:
            if isinstance(value, dict):
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)
            elif isinstance(value, float):
                self.assertTrue(value == value and value not in (float("inf"), float("-inf")))

        check(self.result)

    def test_raw_data_uses_request_rate_sentinel(self) -> None:
        payload = _read_json(DATA_DIR / "loads.json")
        self.assertEqual(payload["closed_loop_loads"][0]["workload"]["request_rate"], "Infinity")
        self.assertEqual(
            [item["offered_request_rate_per_s"] for item in payload["offered_rate_loads"][::2]],
            [2.0, 2.5, 3.0],
        )
        self.assertIsNone(
            self.result["reservation"]["runs"][0]["workload"]["offered_request_rate_per_s"]
        )

    def test_closed_loop_surface_and_decision_boundary(self) -> None:
        closed = self.result["loads"]["closed_loop"]
        self.assertEqual(len(closed["per_load"]), 14)
        expected_rps = {
            "1": 0.32482023519615066,
            "4": 1.1321589684381004,
            "8": 1.9442119082720148,
            "16": 2.630297943613026,
            "24": 2.7571909853373455,
            "32": 2.76911488269696,
            "64": 2.709815192807615,
        }
        for concurrency, expected in expected_rps.items():
            summary = closed["by_concurrency"][concurrency]
            self.assertEqual(summary["samples"], 2)
            self._close(summary["request_throughput_per_s"]["median"], expected)
        expected_ttft = {
            "1": 267.4549969378859,
            "4": 578.8296842947602,
            "8": 1112.1873389929533,
            "16": 2642.3261903692037,
            "24": 4960.77791810967,
            "32": 7604.976940900087,
            "64": 16601.36080556549,
        }
        for concurrency, expected in expected_ttft.items():
            self._close(closed["by_concurrency"][concurrency]["ttft_p50_ms"]["median"], expected)
        expected_queue = {"1": 0.0, "4": 0.0, "8": 0.0, "16": 3.0, "24": 11.0, "32": 19.0, "64": 51.0}
        for concurrency, expected in expected_queue.items():
            self._close(closed["by_concurrency"][concurrency]["queue_peak_requests"]["median"], expected)

        boundary = closed["decision_boundary"]
        self.assertEqual(boundary["max_median_concurrency"], 32)
        self.assertEqual(boundary["threshold_concurrency"], 24)
        self._close(boundary["max_median_request_throughput_per_s"], 2.76911488269696)
        self._close(boundary["threshold_request_throughput_per_s"], 0.95 * 2.76911488269696)
        self._close(boundary["concurrency_16_fraction_of_max_median"], 0.9498695630320927)
        self._close(
            boundary["threshold_concurrency_median_request_throughput_per_s"], 2.7571909853373455
        )

    def test_offered_rate_surface(self) -> None:
        offered = self.result["loads"]["offered_rate"]
        self.assertEqual(len(offered["per_load"]), 6)
        expected_rps = {"2.0": 2.111856309151089, "2.5": 2.5847930007218687, "3.0": 2.4471470131215214}
        expected_ttft = {"2.0": 559.2163319233805, "2.5": 906.8825256545097, "3.0": 5868.5483685694635}
        expected_queue = {"2.0": 2.0, "2.5": 4.0, "3.0": 17.0}
        for rate in ("2.0", "2.5", "3.0"):
            entry = offered["by_offered_rate_per_s"][rate]
            self.assertEqual(entry["samples"], 2)
            self._close(entry["request_throughput_per_s"]["median"], expected_rps[rate])
            self._close(entry["ttft_p50_ms"]["median"], expected_ttft[rate])
            self._close(entry["queue_peak_requests"]["median"], expected_queue[rate])
        self.assertEqual(
            [item["offered_request_rate_per_s"] for item in offered["per_load"]],
            [2.0, 2.0, 2.5, 2.5, 3.0, 3.0],
        )

    def test_prefix_counters_by_variant(self) -> None:
        prefix = self.result["loads"]["prefix"]
        self.assertEqual(len(prefix["per_load"]), 9)
        expected = {
            "exact_prefix": {
                "rps": 2.6277083632087237,
                "delta": 48545.0,
                "hit": 0.998046875,
            },
            "early_miss": {
                "rps": 2.6825504806217615,
                "delta": 665.0,
                "hit": 0.013671875,
            },
            "random_custom": {
                "rps": 2.873657431159371,
                "delta": 0.0,
                "hit": 0.0,
            },
        }
        for variant, values in expected.items():
            entry = prefix["by_variant"][variant]
            self.assertEqual(entry["samples"], 3)
            self._close(entry["request_throughput_per_s"]["median"], values["rps"])
            self._close(entry["cached_token_delta_median"]["median"], values["delta"])
            self._close(entry["prefill_cache_hit_rate_max"]["median"], values["hit"])
            self._close(entry["cached_token_engine_spread"]["median"], 0.0)
        for record in prefix["per_load"]:
            self.assertEqual(record["cached_tokens_delta_prefill"], record["cached_tokens_delta_decode"])
            self.assertEqual(record["cached_token_engine_spread"], 0.0)

    def test_reservation_runs_workload_server_queue_and_pooled_itl(self) -> None:
        reservation = self.result["reservation"]
        self.assertEqual(reservation["run_count"], 6)
        self.assertEqual(reservation["pair_count"], 3)
        self.assertEqual(reservation["request_count"], 960)
        reserved_counts = {"512": 0, "192": 0}
        for run in reservation["runs"]:
            reserved = run["reserved_decode_tokens"]
            self.assertIn(reserved, (512, 192))
            reserved_counts[str(reserved)] += 1
            self.assertEqual(run["requested_requests"], 160)
            self.assertEqual(run["completed_requests"], 160)
            workload = run["workload"]
            self.assertEqual(len(workload["input_lens"]), 160)
            self.assertEqual(set(workload["input_lens"]), {512})
            self.assertEqual(set(workload["output_lens"]), {128})
            self.assertEqual(run["server"]["max_total_num_tokens"], 14609)
            self.assertEqual(run["server"]["num_reserved_decode_tokens"], reserved)
            self.assertEqual(run["server"]["disaggregation_mode"], "decode")
            self.assertEqual(run["server"]["transfer_backend"], "nixl")
            self.assertEqual(
                run["queue"]["peaks_by_engine"]["decode"], 19.0 if reserved == 512 else 13.0
            )
            self.assertEqual(run["queue"]["peak_requests"], 19.0 if reserved == 512 else 13.0)
            self.assertGreater(run["queue"]["sample_counts"]["decode"], 0)
            self.assertEqual(run["metrics"]["itl_interval_count"], 160 * 127)
        self.assertEqual(reserved_counts, {"512": 3, "192": 3})
        self._close(
            reservation["by_reserved_decode_tokens"]["512"]["itl_p50_ms"]["median"],
            24.065923411399126,
        )
        self._close(
            reservation["by_reserved_decode_tokens"]["192"]["itl_p50_ms"]["median"],
            24.422547314316034,
        )

    def test_reservation_paired_comparisons(self) -> None:
        reservation = self.result["reservation"]
        self.assertEqual([pair["pair"] for pair in reservation["pairs"]], [1, 2, 3])
        for pair in reservation["pairs"]:
            self.assertEqual(pair["request_count"], 320)
            self.assertEqual(set(pair["delta_percent"]), set(reservation["comparisons"]))
        throughput_deltas = [
            pair["delta_percent"]["request_throughput_per_s"] for pair in reservation["pairs"]
        ]
        for actual, expected in zip(
            throughput_deltas,
            (22.353982883461338, 9.535918548192907, 37.11890535631529),
        ):
            self._close(actual, expected)
        self._close(
            reservation["pairs"][1]["delta_percent"]["ttft_p99_ms"],
            14.029978335208092,
        )
        comparisons = reservation["comparisons"]
        self.assertEqual(
            set(comparisons),
            {
                "request_throughput_per_s",
                "output_throughput_tok_per_s",
                "ttft_p50_ms",
                "ttft_p95_ms",
                "ttft_p99_ms",
                "itl_p50_ms",
                "itl_p95_ms",
                "itl_p99_ms",
                "e2e_proxy_p50_ms",
                "e2e_proxy_p99_ms",
                "queue_peak_requests",
            },
        )
        self._close(comparisons["request_throughput_per_s"]["delta_percent"], 22.36622811772162)
        self.assertTrue(comparisons["request_throughput_per_s"]["ranges_separated"])
        self._close(comparisons["ttft_p50_ms"]["delta_percent"], -31.50248604587163)
        self.assertTrue(comparisons["ttft_p50_ms"]["ranges_separated"])
        self._close(comparisons["itl_p50_ms"]["delta_percent"], 1.4818625357545552)
        self._close(comparisons["itl_p95_ms"]["delta_percent"], 3.3838738742555794)
        self.assertTrue(comparisons["itl_p95_ms"]["ranges_separated"])
        self.assertTrue(comparisons["ttft_p99_ms"]["ranges_overlap"])
        self.assertFalse(comparisons["ttft_p99_ms"]["ranges_separated"])
        self.assertTrue(comparisons["itl_p99_ms"]["ranges_overlap"])
        self.assertTrue(comparisons["queue_peak_requests"]["ranges_separated"])
        self._close(
            comparisons["request_throughput_per_s"]["paired_delta_percent"][0], throughput_deltas[0]
        )

    def test_hybrid_contrasts_lengths_and_fit(self) -> None:
        hybrid = self.result["hybrid"]
        self.assertEqual(hybrid["run_count"], 6)
        self.assertEqual(hybrid["pair_count"], 3)
        self.assertEqual(hybrid["sample_count"], 90)
        self.assertEqual(hybrid["expected_prompt_lengths"], [128, 512, 1500, 4000, 8000])
        for run in hybrid["runs"]:
            self.assertEqual(run["sample_count"], 15)
            self.assertEqual(
                set(run["workload"]["prompt_length_counts"]), {"128", "512", "1500", "4000", "8000"}
            )
            self.assertTrue(
                all(value == 3 for value in run["workload"]["prompt_length_counts"].values())
            )
            self.assertEqual(run["metrics"]["itl_interval_count"], 15 * 127)
        expected_diff = {
            "128": 142.61631481349468,
            "512": 179.93755638599396,
            "1500": 276.9561717286706,
            "4000": 477.47721895575523,
            "8000": 781.4796781167388,
        }
        expected_coll = {
            "128": 45.77055014669895,
            "512": 51.04406736791134,
            "1500": 109.28097926080227,
            "4000": 156.0132121667266,
            "8000": 155.806427821517,
        }
        expected_pd = {
            "128": 188.26762028038502,
            "512": 230.9816237539053,
            "1500": 389.95533995330334,
            "4000": 664.4717585295439,
            "8000": 1011.0409846529365,
        }
        for length in ("128", "512", "1500", "4000", "8000"):
            entry = hybrid["by_length"][length]
            self._close(entry["paired_difference_median_ms"], expected_diff[length])
            self._close(entry["collocated_median_ms"], expected_coll[length])
            self._close(entry["disaggregated_median_ms"], expected_pd[length])
            self.assertEqual(len(entry["paired_differences_ms"]), 3)
        self._close(hybrid["by_length"]["128"]["paired_difference_min_ms"], 137.64546532183886)
        self._close(hybrid["by_length"]["128"]["paired_difference_max_ms"], 165.84009677171707)
        fit = hybrid["paired_difference_fit"]
        self._close(fit["intercept_ms"], 143.55409942014145)
        self._close(fit["slope_ms_per_token"], 0.08067160133662984)
        self._close(fit["slope_ms_per_1000_tokens"], 80.67160133662985)
        self._close(fit["r_squared"], 0.9982460483449015)
        self._close(
            hybrid["by_topology"]["collocated"]["request_throughput_per_s"]["median"],
            0.537637332350699,
        )
        self._close(
            hybrid["by_topology"]["disaggregated"]["request_throughput_per_s"]["median"],
            0.4408340546043747,
        )

    def test_missing_pairs_and_mismatches(self):
        self._mutate(
            "reservation.json",
            "missing pair arm",
            lambda d: d["pairs"][1].update(candidate_run_key="absent"),
        )
        self._mutate(
            "hybrid.json",
            "missing pair arm",
            lambda d: d["pairs"][1].update(disaggregated_run_key="absent"),
        )
        self._mutate(
            "reservation.json",
            "share one workload",
            lambda d: d["runs"][1]["workload"].update(workload_sha256="0" * 64),
        )

        def disagg(d):
            return next(v for v in d["runs"] if v["topology"] == "disaggregated")

        self._mutate(
            "hybrid.json",
            "control manifest hash mismatch",
            lambda d: disagg(d).update(linked_control_manifest_sha256="0" * 64),
        )
        self._mutate(
            "hybrid.json",
            "workload hash mismatch",
            lambda d: disagg(d)["workload"].update(workload_sha256="0" * 64),
        )

        def reorder(d):
            sizes = disagg(d)["workload"]["input_lens"]
            i = next(i for i, size in enumerate(sizes) if size != sizes[0])
            sizes[i], sizes[0] = sizes[0], sizes[i]

        self._mutate("hybrid.json", "prompt lengths mismatch", reorder)
        self._mutate(
            "reservation.json",
            "input lengths do not match",
            lambda d: d["runs"][0]["workload"].update(input_len=256),
        )

    def test_prefill_peak_does_not_replace_decode_observations(self):
        payload = _read_json(DATA_DIR / "loads.json")
        row = payload["closed_loop_loads"][0]
        row["queue_series"] = [
            {"engine": "prefill", "time_s": [0], "values": [28]},
            {"engine": "decode", "time_s": [0, 1], "values": [0, 2]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp)
            _write_json(target / "loads.json", payload)
            name = "loads_arrays.json.gz"
            (target / name).write_bytes((DATA_DIR / name).read_bytes())
            loads = _analyze_loads(target)["closed_loop"]["per_load"]
        measured = next(x for x in loads if x["load_key"] == row["load_key"])
        self.assertEqual(measured["queue_peak_requests"], 2)
        self.assertEqual(measured["queue_sample_count"], 2)

    def test_coverage_and_measurement_faults(self):
        self._mutate(
            "loads.json",
            "queue series missing",
            lambda d: d["closed_loop_loads"][0].update(queue_series=[]),
        )
        self._mutate(
            "loads.json",
            "non-finite number",
            lambda d: d["closed_loop_loads"][0]["queue_series"][0]["values"].__setitem__(
                0, float("nan")
            ),
        )

        def drop_decode(d):
            row = d["runs"][0]
            row["queue_series"] = [q for q in row["queue_series"] if q["engine"] != "decode"]

        self._mutate("reservation.json", "decode queue series missing", drop_decode)
        self._mutate(
            "hybrid.json", "ttft_seconds length mismatch", lambda d: d["runs"][0]["ttft_seconds"].pop()
        )
        self._mutate("loads.json", "closed-loop load count", lambda d: d["closed_loop_loads"].pop())
        self._mutate(
            "reservation.json",
            "unsupported reserved token setting",
            lambda d: d["runs"][0].update(reserved_decode_tokens=64),
        )
        self._mutate(
            "loads.json",
            "invalid request rate",
            lambda d: d["closed_loop_loads"][0]["workload"].update(request_rate="NaN"),
        )
        self._mutate(
            "loads.json",
            "fixed_qps requires a finite positive rate",
            lambda d: d["offered_rate_loads"][0]["workload"].update(request_rate="Infinity"),
        )

    def test_malformed_intervals(self):
        from .analysis import _timing_arrays

        for delays, itl in [
            ([], [[0.1]]),
            ([float("inf")], [[0.1]]),
            ([0.2], [[]]),
            ([0.2], [[float("nan")]]),
        ]:
            with self.assertRaises(ValueError):
                _timing_arrays({"ttft_seconds": delays, "itl_seconds": itl}, 1, 2, "request")


if __name__ == "__main__":
    unittest.main()
