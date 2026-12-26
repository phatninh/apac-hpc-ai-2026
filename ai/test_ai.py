import itertools
import unittest

from .analysis import audit, classify, opening_wave, score


class JointSLA(unittest.TestCase):
    def test_cartesian_boundaries(self):
        for ttft, itl in itertools.product((0, 2999, 3000, 3000.01), (0, 19, 20, 20.01)):
            row = dict(status="ok", ttft_ms=ttft, itl_ms=itl)
            self.assertEqual(classify(row) == "good", max(ttft / 3000, itl / 20) <= 1)

    def test_denominator_and_exported_rate(self):
        rows = [dict(index=1, phase="warmup")]
        for i in range(30):
            row = dict(index=i + 2, phase="profiling", exported_good=int(i >= 3))
            if i < 3:
                row.update(status=("error", "cancelled", "overflow")[i])
            else:
                row.update(status="ok", ttft_ms=3000, itl_ms=20, input_tokens=3987, output_tokens=199)
            rows.append(row)
        result = audit(rows)
        self.assertEqual(result["fraction"], 0.9)
        self.assertEqual(result["observed_tokens"]["output_tokens"], [199, 199])
        scored = score(
            dict(
                requests=30,
                good=27,
                fraction=result["fraction"],
                exported_goodput_rps=0.21,
                reported_duration_s=120,
                request_rate_rps=30 / (27 / 0.21),
                export_window_s=128.571429,
            )
        )
        self.assertTrue(scored["meets_latency_sla"])
        self.assertEqual(scored["good_tokens_s"], 42)
        with self.assertRaises(ValueError):
            score(scored | {"export_window_s": 120})

    def test_opening_wave_uses_time_not_file_order_or_latency(self):
        first = dict(status="ok", start_offset_ms=0, end_offset_ms=8100, ttft_ms=3001, itl_ms=21)
        fastest = first | dict(start_offset_ms=1, end_offset_ms=4000, ttft_ms=3000, itl_ms=20)
        replacement = first | dict(start_offset_ms=4000, end_offset_ms=7900, itl_ms=16)
        for rows in itertools.permutations([first, fastest, replacement]):
            result = opening_wave(rows)
            self.assertEqual(result["launch_span_ms"], 1)
            self.assertEqual(result["next_start_ms"], 4000)
            self.assertEqual(result["opening"]["requests"], 2)
            self.assertEqual(result["opening"]["both"], 1)
            self.assertEqual(result["later"]["late"], 1)
            self.assertEqual(result["later"]["slow"], 0)
            self.assertEqual(result["opening_median_itl_ms"], {"on_time_start": 20, "late_start": 21})

    def test_no_replacement_is_not_zero_latency(self):
        row = dict(status="error", start_offset_ms=0, end_offset_ms=10)
        result = opening_wave([row])
        self.assertIsNone(result["next_start_ms"])
        self.assertIsNone(result["later"]["max_ttft_ms"])
        self.assertEqual(result["opening"]["errors"], 1)
        for change in [
            dict(start_offset_ms=1),
            dict(end_offset_ms=0),
            dict(start_offset_ms=-1),
            dict(end_offset_ms=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                opening_wave([row | change])

    def test_invalid_measurements_are_not_zero(self):
        for value in [None, -1, float("inf"), float("nan"), True, "0"]:
            with self.assertRaises(ValueError):
                classify({"status": "ok", "ttft_ms": value, "itl_ms": 2})
        with self.assertRaises(ValueError):
            score(dict(requests=3, good=2, fraction=1, exported_goodput_rps=1))

    def test_inconsistent_metadata(self):
        record = dict(
            phase="profiling",
            index=1,
            status="ok",
            ttft_ms=20,
            itl_ms=21,
            input_tokens=4000,
            output_tokens=200,
            exported_good=0,
        )
        for change in [dict(index=2), dict(phase="other"), dict(exported_good=1), dict(phase="warmup")]:
            with self.assertRaises(ValueError):
                audit([record | change])
