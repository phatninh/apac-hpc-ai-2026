import json
import tempfile
import unittest
from pathlib import Path

from .analysis import (
    analyze,
    compare_cd_histories,
    compare_solve_sequences,
    parse_coefficients,
    parse_solver_log,
    partition_stats,
    relative_difference_percent,
    signed_relative_difference_percent,
    within_percent_threshold,
)

DATA_DIR = Path(__file__).resolve().parent / "data"


def _log(steps, average="1.25", measured=2, end=True):
    lines = ["Build  : _87ed40d256-20251219 OPENFOAM=2512", 'Arch   : "label=32;scalar=64"']
    lines += ["nProcs : 128", "node communication : on [type=host] (128 ranks, 1 nodes)"]
    for step in steps:
        lines.append(f"Time = {step}")
    lines.append("Statistics:")
    lines.append(f"    Number of measured time steps = {measured}")
    lines.append(f"    Average wall-clock time per time step = {average}")
    if end:
        lines.append("End")
    return "\n".join(lines) + "\n"


def _coeff(steps, cd_values):
    lines = [
        "# Force and moment coefficients",
        "# Time                  \tCd                      \tCl",
    ]
    for step, cd in zip(steps, cd_values):
        lines.append(f"{step}                       \t{cd:.16e}\t0.1")
    return "\n".join(lines) + "\n"


def _sequence(fields, iterations, initial, final):
    return {
        "fields": list(fields),
        "iterations": {field: list(values) for field, values in iterations.items()},
        "initial_residuals": {field: list(values) for field, values in initial.items()},
        "final_residuals": {field: list(values) for field, values in final.items()},
    }


class ParserTests(unittest.TestCase):
    def test_solver_log_valid_and_missing_step_end(self):
        parsed = parse_solver_log(_log([1, 2, 3]), expected_steps=3)
        self.assertTrue(parsed["step_sequence_valid"])
        self.assertTrue(parsed["end_present"])
        self.assertEqual(parsed["average_s"], 1.25)
        self.assertEqual(parsed["measured_steps"], 2)

        missing_step = parse_solver_log(_log([1, 3]), expected_steps=3)
        self.assertFalse(missing_step["step_sequence_valid"])
        self.assertEqual(missing_step["times"], [1, 3])

        missing_end = parse_solver_log(_log([1, 2, 3], end=False), expected_steps=3)
        self.assertFalse(missing_end["end_present"])
        self.assertTrue(missing_end["step_sequence_valid"])

        duplicate_metric = _log([1, 2, 3]) + ("    Average wall-clock time per time step = 2.0\n")
        ambiguous = parse_solver_log(duplicate_metric, expected_steps=3)
        self.assertEqual(ambiguous["metric_count"], 2)
        self.assertIsNone(ambiguous["average_s"])

    def test_coefficient_parsing_and_malformed_inputs(self):
        parsed = parse_coefficients(_coeff([1, 2, 3], [0.5, 0.4, 0.3]), expected_steps=3)
        self.assertEqual(parsed["steps"], [1, 2, 3])
        self.assertEqual(parsed["cd_history"], [0.5, 0.4, 0.3])
        self.assertTrue(parsed["step_sequence_valid"])

        with self.assertRaises(ValueError):
            parse_coefficients(_coeff([1, 2, 3], [0.5, 0.4, 0.3]), expected_steps=4)
        with self.assertRaises(ValueError):
            parse_coefficients("# Force\n# Time\tCl\n1\t0.2\n")
        with self.assertRaises(ValueError):
            parse_coefficients("# Time\tCd\n1\t0.2\t0.3\n")
        with self.assertRaises(ValueError):
            parse_coefficients("# Time\tCd\n1\tnot-a-number\n2\t0.3\n")
        with self.assertRaises(ValueError):
            parse_coefficients("# Time\tCd\n1\tNaN\n2\t0.3\n")
        with self.assertRaises(ValueError):
            parse_coefficients("# Time\tCd\n1\t0.2\n1\t0.3\n")
        gapped = parse_coefficients(_coeff([1, 3], [0.2, 0.3]))
        self.assertFalse(gapped["step_sequence_valid"])

    def test_cd_boundary_and_denominator(self):
        self.assertAlmostEqual(relative_difference_percent(1.005, 1.0), 0.5, places=12)
        self.assertTrue(within_percent_threshold(1.005, 1.0, 0.5))
        self.assertTrue(within_percent_threshold(0.995, 1.0, 0.5))
        self.assertFalse(within_percent_threshold(0.9949999999999999, 1.0, 0.5))
        self.assertTrue(compare_cd_histories([1.0], [0.995])["endpoint_within_threshold"])
        curve = compare_cd_histories([4, 2, 3], [4, 1, 3])
        self.assertEqual(curve["cd_deviations_pct"], [0, 50, 0])
        self.assertEqual(curve["max_history_step"], 2)
        self.assertTrue(curve["endpoint_within_threshold"])
        self.assertFalse(curve["history_within_threshold"])
        self.assertFalse(within_percent_threshold(1.00501, 1.0, 0.5))
        self.assertFalse(within_percent_threshold(0.995, 1.0, 0.4999))
        self.assertAlmostEqual(relative_difference_percent(2.0, 4.0), 50.0, places=12)
        self.assertAlmostEqual(relative_difference_percent(1.0, -2.0), 150.0, places=12)
        self.assertAlmostEqual(signed_relative_difference_percent(1.005, 1.0), 0.5, places=12)
        self.assertAlmostEqual(signed_relative_difference_percent(0.995, 1.0), -0.5, places=12)
        with self.assertRaises(ValueError):
            relative_difference_percent(0.2, 0.0)
        with self.assertRaises(ValueError):
            relative_difference_percent(float("nan"), 1.0)
        with self.assertRaises(ValueError):
            within_percent_threshold(1.0, 1.0, -0.1)

    def test_cd_history_threshold_boundary_and_mismatches(self):
        same = compare_cd_histories([1.0, 2.0], [1.005, 2.01], 0.5)
        self.assertEqual(same["rows_compared"], 2)
        self.assertAlmostEqual(same["endpoint_Cd_relative_percent"], 0.5, places=10)
        self.assertAlmostEqual(same["max_history_Cd_relative_percent"], 0.5, places=10)
        self.assertEqual(same["max_history_step"], 1)
        self.assertEqual(same["rows_within_threshold"], 2)
        self.assertTrue(same["endpoint_within_threshold"])
        self.assertTrue(same["history_within_threshold"])

        outside = compare_cd_histories([1.0, 2.0], [1.006, 2.0], 0.5)
        self.assertAlmostEqual(outside["max_history_Cd_relative_percent"], 0.6, places=10)
        self.assertEqual(outside["max_history_step"], 1)
        self.assertEqual(outside["rows_within_threshold"], 1)
        self.assertEqual(outside["rows_outside_threshold"], [1])
        self.assertFalse(outside["history_within_threshold"])
        self.assertTrue(outside["endpoint_within_threshold"])

        with self.assertRaises(ValueError):
            compare_cd_histories([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            compare_cd_histories([], [])
        with self.assertRaises(ValueError):
            compare_cd_histories([1.0], [float("inf")])
        with self.assertRaises(ValueError):
            compare_cd_histories([0.0], [0.1])

    def test_mismatched_pair_and_iteration_sequence(self):
        base = _sequence(
            ["Ux", "p"],
            {"Ux": [15, 15], "p": [12, 12]},
            {"Ux": [1.0, 2.0], "p": [3.0, 4.0]},
            {"Ux": [0.1, 0.2], "p": [0.3, 0.4]},
        )
        same = compare_solve_sequences(base, base)
        self.assertTrue(same["field_order_match"])
        self.assertTrue(same["lengths_match"])
        self.assertTrue(same["iterations_match"])
        self.assertEqual(same["residual_max_abs_delta"]["initial"]["Ux"], 0.0)

        changed_iteration = _sequence(
            ["Ux", "p"],
            {"Ux": [15, 14], "p": [12, 12]},
            {"Ux": [1.0, 2.0], "p": [3.0, 4.0]},
            {"Ux": [0.1, 0.2], "p": [0.3, 0.4]},
        )
        mismatch = compare_solve_sequences(base, changed_iteration)
        self.assertTrue(mismatch["field_order_match"])
        self.assertTrue(mismatch["lengths_match"])
        self.assertFalse(mismatch["iterations_match"])

        short = _sequence(
            ["Ux", "p"],
            {"Ux": [15], "p": [12]},
            {"Ux": [1.0], "p": [3.0]},
            {"Ux": [0.1], "p": [0.3]},
        )
        short_mismatch = compare_solve_sequences(base, short)
        self.assertFalse(short_mismatch["lengths_match"])
        self.assertFalse(short_mismatch["iterations_match"])
        self.assertEqual(short_mismatch["residual_max_abs_delta"], {"initial": {}, "final": {}})

        swapped_fields = _sequence(
            ["p", "Ux"],
            {"p": [12, 12], "Ux": [15, 15]},
            {"p": [3.0, 4.0], "Ux": [1.0, 2.0]},
            {"p": [0.3, 0.4], "Ux": [0.1, 0.2]},
        )
        swapped = compare_solve_sequences(base, swapped_fields)
        self.assertFalse(swapped["field_order_match"])
        self.assertFalse(swapped["iterations_match"])

        with self.assertRaises(ValueError):
            compare_solve_sequences("not-an-object", base)


class DatasetTests(unittest.TestCase):
    def test_analyze_exported_dataset(self):
        result = analyze(DATA_DIR)
        self.assertEqual(result["counts"]["aspire_runs"], 30)
        self.assertEqual(result["counts"]["aspire_profiles"], 8)
        self.assertEqual(result["counts"]["aspire_selected_scales"], 3)
        self.assertEqual(result["counts"]["btc_baseline_runs"], 7)
        self.assertEqual(result["counts"]["gadi_basic_runs"], 4)
        self.assertEqual(result["counts"]["gamg_runs"], 3)
        self.assertEqual(result["counts"]["gamg_rows_compared"], 270)
        self.assertEqual(result["counts"]["total_cd_history_rows"], 4290)
        self.assertEqual(result["counts"]["aspire_reference_rows"], 270)
        self.assertEqual(result["counts"]["aspire_reference_columns"], 13)
        self.assertEqual(result["counts"]["four_node_variant_files"], 13)
        self.assertEqual(len(result["aspire"]["runs"]), 30)
        self.assertEqual(result["baselines"]["gadi_stock_core"]["4"]["average_s"], 2.077294335812081)
        self.assertEqual(
            result["baselines"]["aspire_published_scotch_default"]["4"]["average_s"],
            3.575991440657719,
        )
        self.assertEqual(
            result["baselines"]["aspire_published_scotch_xrc_disabled"]["4"]["average_s"],
            3.244752785228187,
        )

        selected = result["aspire"]["matched_reorder1_scales"]
        self.assertEqual(selected["1"]["average_s"], 14.41182699741026)
        self.assertEqual(selected["2"]["average_s"], 6.826625668367089)
        self.assertEqual(selected["4"]["average_s"], 3.117692877959731)
        matched = result["aspire"]["matched_reorder1_scales"]
        self.assertEqual(matched["1"]["profile"], "xrc_disabled_reorder1_node1")
        self.assertEqual(matched["1"]["average_s"], 14.41182699741026)
        presentation = result["aspire"]["presentation_fastest_scales"]
        self.assertEqual(presentation["1"]["profile"], "xrc_disabled_reorder0_node1")
        self.assertAlmostEqual(presentation["1"]["average_s"], 13.64903075923077, places=12)
        self.assertEqual(presentation["2"]["average_s"], 6.826625668367089)
        self.assertEqual(presentation["4"]["average_s"], 3.117692877959731)

        node4 = result["aspire"]["profiles"]["xrc_disabled_reorder1_node4"]
        self.assertEqual(node4["n"], 4)
        self.assertAlmostEqual(node4["min_s"], 3.117692877959731, places=12)
        self.assertAlmostEqual(node4["median_s"], 3.2348235544093953, places=12)
        self.assertAlmostEqual(node4["max_s"], 3.253391172489934, places=12)

        reorder0 = result["aspire"]["profiles"]["xrc_disabled_reorder0_node1"]
        self.assertEqual(reorder0["n"], 10)
        self.assertAlmostEqual(reorder0["min_s"], 13.64903075923077, places=12)
        self.assertAlmostEqual(reorder0["median_s"], 14.590813679410255, places=12)
        self.assertAlmostEqual(reorder0["max_s"], 15.03147825325641, places=12)

        default_selected = result["aspire"]["baseline_comparisons"]["published_scotch_default"]["4"][
            "selected_scale"
        ]
        self.assertAlmostEqual(
            default_selected["relative_difference_percent"], -12.815986008447902, places=10
        )
        xrc_selected = result["aspire"]["baseline_comparisons"]["published_scotch_xrc_disabled"]["4"][
            "selected_scale"
        ]
        self.assertAlmostEqual(
            xrc_selected["relative_difference_percent"], -3.915857868953812, places=10
        )
        self.assertTrue(all(result["aspire"]["btc_condition_checks"].values()))

        reference = result["aspire"]["reference_13_column_comparison"]
        self.assertEqual(reference["columns_compared"], 13)
        self.assertEqual(reference["rows_compared"], 270)
        self.assertTrue(reference["all_values_exact"])
        self.assertEqual(reference["max_abs_delta_overall"], 0.0)
        self.assertEqual([item["rows_compared"] for item in reference["comparisons"]], [40, 80, 150])
        for item in reference["comparisons"]:
            self.assertTrue(item["all_rows_exact"])
            self.assertEqual(item["columns_compared"], 13)
            self.assertEqual(item["max_abs_delta_overall"], 0.0)
        four = result["aspire"]["four_node_variant_identity"]
        self.assertEqual(four["n"], 13)
        self.assertTrue(four["all_full_13_column_hashes_identical"])
        self.assertEqual(len(four["distinct_full_13_column_sha256"]), 1)

        contrast = result["gadi_basic"]["binding_contrast_node4"]
        self.assertAlmostEqual(
            contrast["core_time_reduction_vs_unbound_percent"], 30.571296306553652, places=9
        )
        self.assertAlmostEqual(contrast["unbound_slowdown_vs_core_percent"], 44.03264742135665, places=9)
        self.assertAlmostEqual(
            contrast["endpoint_Cd_relative_percent"], 8.529588698727867e-05, places=12
        )
        self.assertTrue(contrast["solve_iterations_match"])

        gamg = result["gamg"]
        comparisons = {item["nodes"]: item for item in gamg["comparisons"]}
        self.assertEqual(sorted(comparisons), [1, 2, 4])
        self.assertEqual([comparisons[n]["rows_compared"] for n in (1, 2, 4)], [40, 80, 150])
        self.assertAlmostEqual(
            comparisons[1]["endpoint_Cd_relative_percent"], 1.6218005293476723e-05, places=14
        )
        self.assertAlmostEqual(
            comparisons[2]["endpoint_Cd_relative_percent"], 0.0014148874768006353, places=12
        )
        self.assertAlmostEqual(
            comparisons[4]["endpoint_Cd_relative_percent"], 0.01564036025806872, places=12
        )
        self.assertAlmostEqual(
            comparisons[4]["max_history_Cd_relative_percent"], 0.019581567620166, places=12
        )
        self.assertEqual(comparisons[4]["max_history_step"], 148)
        self.assertAlmostEqual(
            comparisons[4]["time_relative_difference_percent"], 0.22862152260865165, places=9
        )
        for item in comparisons.values():
            self.assertTrue(item["endpoint_within_0_5_percent"])
            self.assertTrue(item["history_within_0_5_percent"])
            self.assertTrue(item["solve_sequence_matches"])
            self.assertTrue(item["activation"]["activated"])
            self.assertTrue(all(item["solver_checks"].values()))
        self.assertEqual(gamg["totals"]["rows_compared"], 270)
        self.assertTrue(gamg["totals"]["all_endpoint_within_0_5_percent"])
        self.assertTrue(gamg["totals"]["all_history_within_0_5_percent"])
        self.assertTrue(gamg["totals"]["all_solve_iteration_sequences_identical"])
        self.assertTrue(gamg["totals"]["all_activation_observed"])
        self.assertTrue(gamg["totals"]["all_solver_checks_passed"])
        self.assertAlmostEqual(
            gamg["totals"]["max_history_Cd_relative_percent_overall"], 0.019581567620166, places=12
        )
        self.assertEqual(gamg["totals"]["max_history_relative_overall_step"], 148)
        self.assertFalse(gamg["totals"]["any_observed_lower_time"])
        coverage = result["validation"]["aspire"]
        self.assertTrue(coverage["all_executions_complete"])
        self.assertEqual(coverage["pbs_coefficient_checks_verified"], 29)
        self.assertEqual(coverage["pbs_coefficient_checks_absent"], 1)
        self.assertEqual(coverage["pbs_coefficient_checks_failed"], 0)
        missing = [r["profile"] for r in result["aspire"]["runs"] if r["pbs_coefficient_check"] is None]
        self.assertEqual(missing, ["xrc_disabled_reorder1_node1"])

        json.dumps(result, allow_nan=False)

    def test_partition_counts_both_ends_but_one_cut(self):
        run = next(
            r
            for r in json.loads((DATA_DIR / "gadi_runs.json").read_bytes())["runs"]
            if r["name"] == "basic_stock_core_node4"
        )
        n = run["ranks"]
        mesh = dict(
            run=run["name"],
            cells_by_rank=[1] * n,
            shared_faces=[[i, i + 1, 2] for i in range(n - 1)],
            processor_faces=2 * (n - 1),
        )
        result = partition_stats(mesh, run)
        self.assertEqual(result["cross_host_faces"], 2 * (run["nodes"] - 1))
        self.assertEqual(result["faces_by_rank"], [2] + [4] * (n - 2) + [2])
        mesh["shared_faces"].append([0, 1, 2])
        mesh["processor_faces"] += 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            partition_stats(mesh, run)

    def test_analyze_malformed_or_missing_dataset(self):
        with self.assertRaises(FileNotFoundError):
            analyze(DATA_DIR / "does-not-exist")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "aspire_runs.json",
                "aspire_btc_baselines.json",
                "aspire_reference_checks.json",
                "gadi_runs.json",
                "gamg_runs.json",
                "gadi_partition.json",
            ):
                (root / name).write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze(root)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "aspire_runs.json").write_text("{not json", encoding="utf-8")
            for name in (
                "aspire_btc_baselines.json",
                "aspire_reference_checks.json",
                "gadi_runs.json",
                "gamg_runs.json",
                "gadi_partition.json",
            ):
                (root / name).write_text("{}", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                analyze(root)


if __name__ == "__main__":
    unittest.main()
