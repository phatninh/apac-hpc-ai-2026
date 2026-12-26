"""Tests for the portable deployment-profile reader and dry planner."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from . import analysis

DATA = Path(__file__).resolve().parent / "data"


def _pairs(argv: list[str], flag: str, value: str) -> bool:
    return any(argv[index] == flag and argv[index + 1] == value for index in range(len(argv) - 1))


class ProfileValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles = analysis.load_profiles(DATA)

    def errors(self, profile: dict, known: dict | None = None) -> list[str]:
        return analysis.validate_profile(
            profile, known_profiles=known if known is not None else self.profiles
        )

    def test_dataset_loads_and_analyzes(self) -> None:
        result = analysis.analyze(DATA)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["profile_count"], 12)
        self.assertEqual(result["counts"], {"inference_deployment": 3, "openfoam_batch": 9})
        self.assertTrue(result["validation"]["all_valid"])
        self.assertEqual(result["validation"]["error_count"], 0)
        self.assertNotIn("ai-team-managed__vs__ai-team-direct", result["metrics"]["deltas"])
        self.assertIn("ai-team-direct__vs__ai-team-managed", result["metrics"]["deltas"])
        self.assertEqual(result["metrics"]["openfoam"]["work_nodes_counts"], {"1": 3, "2": 3, "4": 3})
        self.assertEqual(
            result["metrics"]["openfoam"]["rank_steps_by_profile"]["hpc-gadi-agglomerator-4node"], 62400
        )
        self.assertEqual(
            result["metrics"]["openfoam"]["rank_steps_by_profile"]["hpc-aspire-scotch-4node"], 76800
        )
        self.assertEqual(result["metrics"]["inference"]["gpu_slots_by_profile"]["ai-team-managed"], 16)
        self.assertEqual(
            result["profiles"]["hpc-gadi-agglomerator-4node"]["metrics"]["dictionary_delta_entries"],
            2,
        )

    def test_gpu_overlap_rejected(self) -> None:
        profile = copy.deepcopy(self.profiles["ai-btc-reference"])
        profile["workers"][3]["gpus"] = [3, 4, 5, 6]
        found = self.errors(profile)
        self.assertTrue(any("overlap" in item.lower() for item in found), found)
        self.assertTrue(any("unassigned" in item.lower() for item in found), found)

    def test_mismatched_role_card_count_rejected(self) -> None:
        profile = copy.deepcopy(self.profiles["ai-team-managed"])
        profile["workers"][0]["gpus"] = [0, 1, 2]
        found = self.errors(profile)
        self.assertTrue(
            any("tensor_parallel" in item and "does not match" in item for item in found), found
        )
        ep_profile = copy.deepcopy(self.profiles["ai-team-managed"])
        ep_profile["workers"][2]["expert_parallel"] = 6
        found = self.errors(ep_profile)
        self.assertTrue(
            any("expert_parallel" in item and "incompatible" in item for item in found), found
        )

    def test_concurrency_validation_and_plan_argv(self) -> None:
        zero = copy.deepcopy(self.profiles["ai-team-managed"])
        zero["benchmark"]["concurrency"] = 0
        self.assertTrue(any("concurrency" in item for item in self.errors(zero)))
        mismatch = copy.deepcopy(self.profiles["ai-team-managed"])
        mismatch["benchmark"]["concurrency"] = 39
        self.assertTrue(any("workers_max" in item for item in self.errors(mismatch)))
        plan = analysis.plan_profile(self.profiles["ai-team-managed"], self.profiles)
        phase = next(item for item in plan["phases"] if item["id"] == "official_benchmark")
        argv = phase["command"]["argv"]
        self.assertTrue(_pairs(argv, "--concurrency", "38"))
        self.assertTrue(_pairs(argv, "--workers-max", "38"))
        self.assertTrue(_pairs(argv, "--warmup-duration", "60"))
        self.assertTrue(_pairs(argv, "--benchmark-duration", "120"))
        self.assertTrue(_pairs(argv, "--benchmark-grace-period", "30"))
        self.assertTrue(_pairs(argv, "--synthetic-input-tokens-mean", "4000"))
        self.assertTrue(_pairs(argv, "--output-tokens-mean", "200"))
        self.assertTrue(_pairs(argv, "--num-dataset-entries", "12800"))
        self.assertTrue(_pairs(argv, "--random-seed", "2026"))
        self.assertTrue(_pairs(argv, "--cache-bust", "first_turn_prefix"))
        self.assertTrue(_pairs(argv, "--goodput", "time_to_first_token:3000 inter_token_latency:20"))
        self.assertTrue(_pairs(argv, "--ui", "simple"))

    def test_workload_drift_rejected(self):
        for key, value in [
            ("random_seed", 42),
            ("benchmark_duration_seconds", 119),
            ("synthetic_input_tokens_mean", 3999),
            ("cache_bust", "none"),
            ("output_tokens_stddev", 1),
            ("min_good_request_fraction", 0.89),
        ]:
            profile = copy.deepcopy(self.profiles["ai-team-direct"])
            profile["benchmark"][key] = value
            with self.assertRaises(analysis.ProfileError):
                analysis.plan_profile(profile, self.profiles)
        case = copy.deepcopy(self.profiles["hpc-gadi-stock-4node"])
        case["resources"]["steps"] = 149
        with self.assertRaises(analysis.ProfileError):
            analysis.plan_profile(case, self.profiles)

    def test_hpc_count_validation(self) -> None:
        profile = copy.deepcopy(self.profiles["hpc-gadi-agglomerator-4node"])
        profile["resources"]["ranks"] = 415
        found = self.errors(profile)
        self.assertTrue(any("ranks must equal" in item for item in found), found)
        self.assertTrue(any("mpi.np" in item for item in found), found)
        layout = copy.deepcopy(self.profiles["hpc-aspire-scotch-4node"])
        layout["decomposition"]["method"] = "hierarchical"
        layout["decomposition"]["n_hierarchical"] = [16, 4, 4]
        self.assertTrue(any("layout product" in item for item in self.errors(layout)))

    def test_permitted_dictionary_delta(self) -> None:
        stock = copy.deepcopy(self.profiles["hpc-gadi-stock-4node"])
        self.assertIsNone(stock["dictionary_delta"])
        plan = analysis.plan_profile(self.profiles["hpc-gadi-agglomerator-4node"], self.profiles)
        ids = [phase["id"] for phase in plan["phases"]]
        self.assertEqual(
            ids,
            [
                "decompose",
                "restore",
                "renumber",
                "potential",
                "boundary",
                "apply_solver_delta",
                "solver",
            ],
        )
        self.assertLess(ids.index("boundary"), ids.index("apply_solver_delta"))
        self.assertLess(ids.index("apply_solver_delta"), ids.index("solver"))
        for stage_id in ("renumber", "potential", "boundary"):
            phase = next(item for item in plan["phases"] if item["id"] == stage_id)
            self.assertIn("dictionary_check", phase)
        solver = next(item for item in plan["phases"] if item["id"] == "solver")
        self.assertEqual(
            solver["command"]["argv"][-4:],
            ["simpleFoam", "-parallel", "-debug-switch", "masterCoarsest=1"],
        )
        delta = plan["dictionary_delta"]
        self.assertEqual(
            delta["settings"],
            [
                {"key": "processorAgglomerator", "value": "masterCoarsest"},
                {"key": "nProcessorsPerMaster", "value": "104"},
            ],
        )
        extra = copy.deepcopy(self.profiles["hpc-gadi-agglomerator-4node"])
        extra["dictionary_delta"]["settings"].append({"key": "smoother", "value": "GaussSeidel"})
        self.assertTrue(any("only the two permitted" in item for item in self.errors(extra)))
        wrong_count = copy.deepcopy(self.profiles["hpc-gadi-agglomerator-4node"])
        wrong_count["dictionary_delta"]["settings"][1]["value"] = "208"
        self.assertTrue(any("only the two permitted" in item for item in self.errors(wrong_count)))
        wrong_stage = copy.deepcopy(self.profiles["hpc-gadi-agglomerator-4node"])
        wrong_stage["dictionary_delta"]["applied_after_stage"] = "potential"
        self.assertTrue(any("only the two permitted" in item for item in self.errors(wrong_stage)))
        stock["dictionary_delta"] = copy.deepcopy(
            self.profiles["hpc-gadi-agglomerator-4node"]["dictionary_delta"]
        )
        self.assertTrue(any("stock variant" in item for item in self.errors(stock)))
        illegal_edit = copy.deepcopy(self.profiles["hpc-gadi-stock-1node"])
        illegal_edit["case_setup"]["edits"].append(
            {"file": "system/fvSolution", "key": "solver", "value": "PCG"}
        )
        self.assertTrue(any("not a permitted case edit" in item for item in self.errors(illegal_edit)))
        stock_extra = copy.deepcopy(self.profiles["hpc-gadi-stock-1node"])
        stock_extra["solver_extra_args"] = ["-debug-switch", "masterCoarsest=1"]
        self.assertTrue(any("stock variant" in item for item in self.errors(stock_extra)))

    def test_ai_plan_vectors_and_lifecycle(self) -> None:
        plan = analysis.plan_profile(self.profiles["ai-team-managed"], self.profiles)
        self.assertEqual(plan["mode"], "dry-plan")
        self.assertFalse(plan["executed"])
        self.assertFalse(plan["shell_invoked"])
        self.assertTrue(all(phase["performed"] is False for phase in plan["phases"]))
        ids = [phase["id"] for phase in plan["phases"]]
        self.assertEqual(
            ids,
            [
                "prewarm_model_files",
                "launch_workers",
                "worker_health",
                "pair_warmup_0",
                "pair_warmup_1",
                "launch_router",
                "router_health",
                "production_gateway_warmup",
                "official_benchmark",
                "release_processes",
                "accept_artifacts",
            ],
        )
        workers = next(item for item in plan["phases"] if item["id"] == "launch_workers")["commands"]
        self.assertEqual(len(workers), 3)
        self.assertEqual(
            workers[0]["argv"],
            [
                "python3",
                "-m",
                "sglang.launch_server",
                "--model-path",
                "@model_directory",
                "--served-model-name",
                "qwen",
                "--trust-remote-code",
                "--context-length",
                "8192",
                "--tp-size",
                "4",
                "--mem-fraction-static",
                "0.90",
                "--disaggregation-mode",
                "prefill",
                "--disaggregation-transfer-backend",
                "nixl",
                "--disaggregation-bootstrap-port",
                "9000",
                "--chunked-prefill-size",
                "4096",
                "--max-prefill-tokens",
                "8192",
                "--host",
                "0.0.0.0",
                "--port",
                "30100",
            ],
        )
        self.assertEqual(workers[0]["env"]["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        self.assertEqual(workers[0]["env"]["UCX_NET_DEVICES"], "@transport_devices")
        self.assertIn("@transport_devices", plan["symbolic_tokens"])
        decode = workers[2]["argv"]
        self.assertTrue(_pairs(decode, "--ep-size", "8"))
        self.assertTrue(_pairs(decode, "--max-running-requests", "256"))
        self.assertNotIn("--chunked-prefill-size", decode)
        router = next(item for item in plan["phases"] if item["id"] == "launch_router")["command"][
            "argv"
        ]
        self.assertEqual(router.count("--prefill"), 2)
        self.assertEqual(router.count("--decode"), 1)
        pair = next(item for item in plan["phases"] if item["id"] == "pair_warmup_0")
        self.assertTrue(_pairs(pair["command"]["argv"], "--port", "8001"))
        self.assertEqual(pair["warmup"]["expected_workers"], 2)
        serialized = json.dumps(plan)
        self.assertIn("dry-plan", serialized)
        direct = analysis.plan_profile(self.profiles["ai-team-direct"], self.profiles)
        self.assertNotIn("pair_warmup_0", [phase["id"] for phase in direct["phases"]])
        self.assertEqual(len(direct["phases"]), 7)
        managed_delta = analysis.config_delta("ai-btc-reference", "ai-team-managed", self.profiles)
        changed = {item["path"]: item for item in managed_delta["changes"]}
        self.assertEqual(changed["benchmark.concurrency"]["from"], 32)
        self.assertEqual(changed["benchmark.concurrency"]["to"], 38)
        self.assertEqual(changed["prefill_effective.chunked_prefill_size"]["from"], 8192)
        self.assertEqual(changed["prefill_effective.chunked_prefill_size"]["to"], 4096)
        self.assertEqual(changed["topology.decode_worker_count"]["from"], 2)
        self.assertEqual(changed["topology.decode_worker_count"]["to"], 1)
        self.assertEqual(changed["topology.sum_of_configured_decode_caps"]["from"], 512)
        self.assertEqual(changed["topology.sum_of_configured_decode_caps"]["to"], 256)
        lifecycle_delta = analysis.config_delta("ai-team-direct", "ai-team-managed", self.profiles)
        lifecycle_paths = {item["path"] for item in lifecycle_delta["changes"]}
        self.assertIn("resources.walltime_seconds", lifecycle_paths)
        self.assertIn("lifecycle.phase_ids", lifecycle_paths)

    def test_hpc_plan_commands(self) -> None:
        aspire = analysis.plan_profile(self.profiles["hpc-aspire-scotch-4node"], self.profiles)
        self.assertEqual(
            [phase["id"] for phase in aspire["phases"]],
            ["transport_probe", "decompose", "restore", "renumber", "potential", "boundary", "solver"],
        )
        self.assertTrue(all(phase["performed"] is False for phase in aspire["phases"]))
        self.assertEqual(aspire["phases"][0]["command"]["argv"][-1], "./mpi_transport_probe")
        self.assertEqual(aspire["phases"][1]["command"]["argv"], ["decomposePar", "-constant"])
        renumber = next(item for item in aspire["phases"] if item["id"] == "renumber")["command"]["argv"]
        self.assertEqual(
            renumber,
            [
                "mpirun",
                "-np",
                "512",
                "--ppn",
                "128",
                "--depth",
                "1",
                "--cpu-bind",
                "depth",
                "renumberMesh",
                "-constant",
                "-overwrite",
                "-parallel",
            ],
        )
        self.assertEqual(aspire["environment"]["set"]["MPICH_RANK_REORDER_METHOD"], "1")
        self.assertEqual(aspire["environment"]["unset"], ["FI_OFI_RXM_USE_SRX"])
        stock = analysis.plan_profile(self.profiles["hpc-gadi-stock-1node"], self.profiles)
        self.assertEqual(
            [phase["id"] for phase in stock["phases"]], ["renumber", "potential", "boundary", "solver"]
        )
        prepared = next(item for item in stock["prerequisites"] if item["id"] == "prepared_case")
        self.assertEqual(
            [item["argv"] for item in prepared["prerequisite_commands"]],
            [["decomposePar", "-constant"], ["restore0Dir", "-processor"]],
        )
        self.assertEqual(stock["phases"][0]["depends_on"], ["prepared_case"])
        stock_renumber = stock["phases"][0]["command"]["argv"]
        self.assertEqual(
            stock_renumber,
            [
                "mpirun",
                "-np",
                "104",
                "--bind-to",
                "core",
                "--report-bindings",
                "renumberMesh",
                "-constant",
                "-overwrite",
                "-parallel",
            ],
        )
        agg_one = analysis.plan_profile(self.profiles["hpc-gadi-agglomerator-1node"], self.profiles)
        self.assertTrue(_pairs(agg_one["phases"][2]["command"]["argv"], "--host", "<host-0>:104"))
        self.assertIn("<host-0>", agg_one["symbolic_tokens"])
        agg_four = analysis.plan_profile(self.profiles["hpc-gadi-agglomerator-4node"], self.profiles)
        self.assertNotIn("--host", agg_four["phases"][2]["command"]["argv"])
        self.assertEqual(agg_four["phases"][2]["command"]["argv"][2], "416")

    def test_cli_plan_validate_analyze(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = analysis.main(["--data", str(DATA), "validate"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output.getvalue())["valid"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = analysis.main(["--data", str(DATA), "plan", "ai-team-managed"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["mode"], "dry-plan")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = analysis.main(["--data", str(DATA), "delta", "ai-btc-reference", "ai-team-direct"])
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["base"], "ai-btc-reference")
        self.assertEqual(payload["target"], "ai-team-direct")
        with tempfile.TemporaryDirectory() as directory:
            broken = copy.deepcopy(self.profiles["ai-btc-reference"])
            broken["benchmark"]["concurrency"] = 0
            Path(directory, "ai-btc-reference.json").write_text(
                json.dumps(broken, indent=2) + "\n", encoding="utf-8"
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = analysis.main(["--data", directory, "validate"])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(output.getvalue())["valid"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = analysis.main(["--data", directory, "plan", "ai-btc-reference"])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(output.getvalue())["valid"])


if __name__ == "__main__":
    unittest.main()
