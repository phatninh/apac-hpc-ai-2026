"""Read-only numerical analysis for the offline HPC OpenFOAM dataset.

The public data directory contains cleaned numeric histories and extracted
validation evidence. No raw logs are read here.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from decimal import Decimal

DATASET_FILES = (
    "aspire_runs.json",
    "aspire_btc_baselines.json",
    "aspire_reference_checks.json",
    "gadi_runs.json",
    "gamg_runs.json",
    "gadi_partition.json",
)
CD_THRESHOLD_PERCENT = 0.5
PREP_KEYS = ("decompose", "renumber", "potential", "boundary")


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out


def relative_difference_percent(candidate: float, baseline: float) -> float:
    """Absolute relative difference in percent, with baseline Cd denominator."""
    candidate_value = _number(candidate, "candidate")
    baseline_value = _number(baseline, "baseline")
    if baseline_value == 0:
        raise ValueError("baseline must be non-zero for relative difference")
    return abs(candidate_value - baseline_value) / abs(baseline_value) * 100.0


def signed_relative_difference_percent(candidate: float, baseline: float) -> float:
    """Signed relative difference in percent, with baseline denominator."""
    candidate_value = _number(candidate, "candidate")
    baseline_value = _number(baseline, "baseline")
    if baseline_value == 0:
        raise ValueError("baseline must be non-zero for relative difference")
    return (candidate_value - baseline_value) / abs(baseline_value) * 100.0


def within_percent_threshold(candidate: float, baseline: float, threshold_percent: float) -> bool:
    threshold = _number(threshold_percent, "threshold_percent")
    if threshold < 0:
        raise ValueError("threshold_percent must be non-negative")
    # Test the decimal values without cancellation at the inclusive lower bound.
    base = Decimal(str(_number(baseline, "baseline")))
    value = Decimal(str(_number(candidate, "candidate")))
    if base == 0:
        raise ValueError("baseline must be non-zero for relative difference")
    return abs(value - base) * 100 <= abs(base) * Decimal(str(threshold))


def parse_solver_log(text: str, expected_steps: int | None = None) -> dict:
    """Parse the printed solver statistic and step/end validation markers."""
    if not isinstance(text, str):
        raise ValueError("solver log must be text")
    times = [int(value) for value in re.findall(r"^Time =\s*(\d+)\s*$", text, re.M)]
    metric_matches = re.findall(r"Average wall-clock time per time step\s*=\s*([^\s]+)", text)
    average = None
    if len(metric_matches) == 1:
        try:
            value = float(metric_matches[0])
            if math.isfinite(value) and value > 0:
                average = value
        except ValueError:
            average = None
    measured_matches = re.findall(r"Number of measured time steps\s*=\s*(\d+)", text)
    expected = (
        list(range(1, len(times) + 1)) if expected_steps is None else list(range(1, expected_steps + 1))
    )
    return {
        "times": times,
        "metric_count": len(metric_matches),
        "average_s": average,
        "measured_steps": int(measured_matches[0]) if len(measured_matches) == 1 else None,
        "end_present": bool(re.search(r"^End\s*$", text, re.M)),
        "step_sequence_valid": bool(times) and times == expected,
    }


def parse_coefficients(text: str, expected_steps: int | None = None) -> dict:
    """Parse the Cd column and step sequence from coefficient.dat text."""
    if not isinstance(text, str):
        raise ValueError("coefficient data must be text")
    columns = None
    cd_index = None
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("#").split()
            if "Cd" in tokens and "Time" in tokens:
                if columns is not None:
                    raise ValueError("ambiguous coefficient header")
                columns = tokens
                cd_index = tokens.index("Cd")
            continue
        if columns is None:
            raise ValueError("coefficient data before header")
        rows.append(stripped.split())
    if columns is None or cd_index is None:
        raise ValueError("missing Cd coefficient header")
    steps = []
    history = []
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("malformed coefficient row width")
        try:
            step_float = float(row[0])
            cd_value = float(row[cd_index])
        except ValueError as exc:
            raise ValueError("non-numeric coefficient row") from exc
        if not math.isfinite(step_float) or not math.isfinite(cd_value):
            raise ValueError("non-finite coefficient row")
        if step_float != int(step_float):
            raise ValueError("non-integer coefficient step")
        step = int(step_float)
        if step in steps:
            raise ValueError("duplicate coefficient step")
        steps.append(step)
        history.append(cd_value)
    if not steps:
        raise ValueError("empty coefficient history")
    if expected_steps is not None and steps != list(range(1, expected_steps + 1)):
        raise ValueError("coefficient step sequence mismatch")
    return {
        "columns": columns,
        "steps": steps,
        "cd_history": history,
        "row_count": len(rows),
        "step_sequence_valid": steps == list(range(1, len(steps) + 1)),
    }


def compare_cd_histories(
    baseline_history: list[float],
    candidate_history: list[float],
    threshold_percent: float = CD_THRESHOLD_PERCENT,
) -> dict:
    """Compare full Cd histories row by row with baseline denominator."""
    threshold = _number(threshold_percent, "threshold_percent")
    if threshold < 0:
        raise ValueError("threshold_percent must be non-negative")
    if not isinstance(baseline_history, list) or not isinstance(candidate_history, list):
        raise ValueError("coefficient histories must be lists")
    if not baseline_history or len(baseline_history) != len(candidate_history):
        raise ValueError("coefficient histories must be non-empty and equal length")
    base = [_number(value, "baseline Cd") for value in baseline_history]
    cand = [_number(value, "candidate Cd") for value in candidate_history]
    differences = [relative_difference_percent(c, b) for b, c in zip(base, cand)]
    max_value = max(differences)
    max_index = differences.index(max_value)
    outside = [
        i for i, (c, b) in enumerate(zip(cand, base), 1) if not within_percent_threshold(c, b, threshold)
    ]
    return {
        "rows_compared": len(base),
        "cd_deviations_pct": differences,
        "endpoint_Cd_relative_percent": differences[-1],
        "endpoint_Cd_signed_delta": cand[-1] - base[-1],
        "max_history_Cd_relative_percent": max_value,
        "max_history_step": max_index + 1,
        "max_history_baseline_cd": base[max_index],
        "max_history_candidate_cd": cand[max_index],
        "rows_within_threshold": len(base) - len(outside),
        "rows_outside_threshold": outside,
        "endpoint_within_threshold": len(base) not in outside,
        "history_within_threshold": not outside,
        "cd_values_equal": base == cand,
    }


def compare_solve_sequences(baseline: dict, candidate: dict) -> dict:
    """Compare per-field fixed-iteration counts and residual deltas."""
    if not isinstance(baseline, dict) or not isinstance(candidate, dict):
        raise ValueError("solve sequences must be objects")
    base_fields = list(baseline.get("fields", []))
    cand_fields = list(candidate.get("fields", []))
    field_order_match = base_fields == cand_fields and bool(base_fields)
    base_iterations = baseline.get("iterations", {})
    cand_iterations = candidate.get("iterations", {})
    if not isinstance(base_iterations, dict) or not isinstance(cand_iterations, dict):
        raise ValueError("solve iteration data must be objects")
    lengths = {}
    iterations_match = field_order_match
    if field_order_match:
        for field in base_fields:
            b = list(base_iterations.get(field, []))
            c = list(cand_iterations.get(field, []))
            lengths[field] = (len(b), len(c))
            if len(b) != len(c) or b != c:
                iterations_match = False
            for value in b + c:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError("solve iteration counts must be integers")
    lengths_match = bool(lengths) and all(b == c for b, c in lengths.values())
    residual_delta = {"initial": {}, "final": {}}
    if field_order_match and lengths_match:
        for kind, key in (("initial", "initial_residuals"), ("final", "final_residuals")):
            base_residuals = baseline.get(key, {})
            cand_residuals = candidate.get(key, {})
            if not isinstance(base_residuals, dict) or not isinstance(cand_residuals, dict):
                raise ValueError("solve residual data must be objects")
            for field in base_fields:
                b = base_residuals.get(field, [])
                c = cand_residuals.get(field, [])
                if not isinstance(b, list) or not isinstance(c, list) or len(b) != len(c):
                    raise ValueError("solve residual lengths mismatch")
                residual_delta[kind][field] = max(
                    (
                        abs(_number(cv, "candidate residual") - _number(bv, "baseline residual"))
                        for bv, cv in zip(b, c)
                    ),
                    default=0.0,
                )
    return {
        "field_order_match": field_order_match,
        "lengths_match": lengths_match,
        "iterations_match": bool(iterations_match),
        "residual_max_abs_delta": residual_delta,
    }


def _dist(values: list[float]) -> dict:
    if not values:
        raise ValueError("empty distribution")
    numbers = [_number(value, "distribution value") for value in values]
    return {
        "n": len(numbers),
        "min": min(numbers),
        "median": statistics.median(numbers),
        "max": max(numbers),
        "mean": statistics.fmean(numbers),
    }


def _require_dict(obj, label: str) -> dict:
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be an object")
    return obj


def _require_list(obj, label: str) -> list:
    if not isinstance(obj, list):
        raise ValueError(f"{label} must be a list")
    return obj


def _require_str(obj, key: str, label: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label}.{key} must be a non-empty string")
    return value


def _require_int(obj, key: str, label: str, positive: bool = True) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}.{key} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{label}.{key} must be positive")
    return value


def _validate_run(run, label: str, per_node_ranks: int) -> dict:
    run = _require_dict(run, label)
    _require_str(run, "name", label)
    nodes = _require_int(run, "nodes", label)
    ranks = _require_int(run, "ranks", label)
    steps = _require_int(run, "steps", label)
    if ranks != nodes * per_node_ranks:
        raise ValueError(f"{label} ranks do not match node count")
    average = _number(run.get("average_s"), f"{label}.average_s")
    if average <= 0:
        raise ValueError(f"{label}.average_s must be positive")
    endpoint = _number(run.get("endpoint_Cd"), f"{label}.endpoint_Cd")
    history = _require_list(run.get("coefficient_history"), f"{label}.coefficient_history")
    if len(history) != steps:
        raise ValueError(f"{label}.coefficient_history length does not match steps")
    for value in history:
        _number(value, f"{label}.coefficient_history value")
    if _number(history[-1], f"{label}.coefficient_history last") != endpoint:
        raise ValueError(f"{label}.endpoint_Cd does not match history last value")
    if run.get("coefficient_rows") != steps:
        raise ValueError(f"{label}.coefficient_rows does not match steps")
    for key in ("solver_steps_sequence_valid", "solver_end_present", "coefficient_steps_valid"):
        if not isinstance(run.get(key), bool):
            raise ValueError(f"{label}.{key} must be boolean")
    prep = _require_dict(run.get("prep_end"), f"{label}.prep_end")
    for key in PREP_KEYS:
        if not isinstance(prep.get(key), bool):
            raise ValueError(f"{label}.prep_end.{key} must be boolean")
    return run


def _prep_ok(run: dict) -> bool:
    return all(run["prep_end"].get(key) is True for key in PREP_KEYS)


def _binding_ok(run: dict) -> bool:
    ev = run.get("binding_evidence", {})
    if not isinstance(ev, dict):
        return False
    complete = (
        ev.get("all_expected_ranks_reported") is True
        and ev.get("missing_ranks") == 0
        and ev.get("unexpected_ranks") == 0
        and ev.get("duplicate_ranks") == 0
        and ev.get("reports_total") == run["ranks"]
    )
    requested = run.get("binding_requested", "core")
    if requested == "none":
        return complete and ev.get("not_bound_reports") == run["ranks"] and ev.get("bound_reports") == 0
    return (
        complete
        and ev.get("bound_reports") == run["ranks"]
        and ev.get("not_bound_reports") == 0
        and ev.get("rank_blocks_contiguous") is True
        and ev.get("core_index_matches_rank_mod_group") is True
        and ev.get("hwt_zero") is True
    )


def _load_data(data) -> dict:
    data_dir = Path(data)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")
    loaded = {}
    for filename in DATASET_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing dataset file: {filename}")
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        loaded[filename] = _require_dict(payload, filename)
    return loaded


def partition_stats(mesh, run):
    """Count each undirected interface once, but charge both incident ranks."""
    n = run["ranks"]
    binding = run["binding_evidence"]
    width = n // run["nodes"]
    if (
        mesh["run"] != run["name"]
        or run["binding_requested"] != "core"
        or not _binding_ok(run)
        or binding["host_count"] != run["nodes"]
        or binding["ranks_per_host"] != [width]
        or n != width * run["nodes"]
    ):
        raise ValueError("Partition requires matching, contiguous host placement")
    cells = mesh["cells_by_rank"]
    if len(cells) != n or any(type(x) is not int or x <= 0 for x in cells):
        raise ValueError("Expected one positive cell count per rank")
    faces = [0] * n
    seen = set()
    total = external = 0
    for i, j, count in mesh["shared_faces"]:
        if (
            any(type(x) is not int for x in (i, j, count))
            or not 0 <= i < j < n
            or count <= 0
            or (i, j) in seen
        ):
            raise ValueError("Invalid or duplicate rank interface")
        seen.add((i, j))
        faces[i] += count
        faces[j] += count
        total += count
        if i // width != j // width:
            external += count
    if total != mesh["processor_faces"] or not all(faces):
        raise ValueError("Incomplete partition interfaces")
    return {
        **mesh,
        "ranks_per_host": width,
        "faces_by_rank": faces,
        "cross_host_faces": external,
        "cross_host_fraction": external / total,
        "cells": sum(cells),
        "max_cells_over_mean_pct": 100 * (max(cells) / statistics.fmean(cells) - 1),
        "max_faces_over_mean_pct": 100 * (max(faces) / statistics.fmean(faces) - 1),
    }


def analyze(data) -> dict:
    """Return the complete JSON-serializable HPC numerical analysis."""
    loaded = _load_data(data)
    aspire_payload = loaded["aspire_runs.json"]
    btc_payload = loaded["aspire_btc_baselines.json"]
    reference_payload = loaded["aspire_reference_checks.json"]
    gadi_payload = loaded["gadi_runs.json"]
    gamg_payload = loaded["gamg_runs.json"]

    aspire_runs = [
        _validate_run(run, "aspire run", 128)
        for run in _require_list(aspire_payload.get("runs"), "aspire runs")
    ]
    btc_runs = [
        _validate_run(run, "btc baseline", 128)
        for run in _require_list(btc_payload.get("runs"), "btc baseline runs")
    ]
    gadi_runs = [
        _validate_run(run, "gadi basic run", 104)
        for run in _require_list(gadi_payload.get("runs"), "gadi basic runs")
    ]
    gamg_runs = [
        _validate_run(run, "gamg candidate run", 104)
        for run in _require_list(gamg_payload.get("runs"), "gamg candidate runs")
    ]

    # ASPIRE distributions, selected rows, and validation summary.
    aspire_profiles: dict[str, list[dict]] = {}
    for run in sorted(aspire_runs, key=lambda item: item["name"]):
        aspire_profiles.setdefault(run["profile"], []).append(run)
    profile_stats = {}
    for profile, runs_for_profile in sorted(aspire_profiles.items()):
        nodes = {run["nodes"] for run in runs_for_profile}
        steps = {run["steps"] for run in runs_for_profile}
        ranks = {run["ranks"] for run in runs_for_profile}
        if len(nodes) != 1 or len(steps) != 1 or len(ranks) != 1:
            raise ValueError(f"inconsistent profile group {profile}")
        stats = _dist([run["average_s"] for run in runs_for_profile])
        profile_stats[profile] = {
            "profile": profile,
            "nodes": nodes.pop(),
            "ranks": ranks.pop(),
            "steps": steps.pop(),
            "n": stats["n"],
            "min_s": stats["min"],
            "median_s": stats["median"],
            "max_s": stats["max"],
            "mean_s": stats["mean"],
            "runs": [run["name"] for run in runs_for_profile],
        }
    selected_runs = [run for run in aspire_runs if run.get("selected_for_scale") is True]
    selected_by_node = {}
    for run in sorted(selected_runs, key=lambda item: (item["nodes"], item["name"])):
        selected_by_node[str(run["nodes"])] = {
            "name": run["name"],
            "profile": run["profile"],
            "nodes": run["nodes"],
            "ranks": run["ranks"],
            "steps": run["steps"],
            "average_s": run["average_s"],
            "endpoint_Cd": run["endpoint_Cd"],
        }
    if sorted(r["nodes"] for r in gamg_runs) != [1, 2, 4] or sorted(
        r["nodes"] for r in selected_runs
    ) != [1, 2, 4]:
        raise ValueError("Incomplete or duplicate node scales")
    fastest_by_node: dict[int, dict] = {}
    for run in aspire_runs:
        node = run["nodes"]
        if node not in fastest_by_node or run["average_s"] < fastest_by_node[node]["average_s"]:
            fastest_by_node[node] = run
    presentation_fastest = {}
    for node, run in sorted(fastest_by_node.items()):
        presentation_fastest[str(node)] = {
            "name": run["name"],
            "profile": run["profile"],
            "nodes": run["nodes"],
            "ranks": run["ranks"],
            "steps": run["steps"],
            "average_s": run["average_s"],
            "endpoint_Cd": run["endpoint_Cd"],
        }

    def aspire_execution_complete(run: dict) -> bool:
        pbs = run.get("pbs_output", {})
        pbs_ok = (
            isinstance(pbs, dict)
            and pbs.get("exit_code_zero") is True
            and pbs.get("completion_marker") is True
            and pbs.get("probe_finalize_ranks") == run["ranks"]
            and pbs.get("ranks_match") is True
            and pbs.get("nodes_match") is True
            and pbs.get("steps_match") is True
        )
        rank_ok = (
            run.get("rank_count_logged") == run["ranks"]
            and run.get("pstream_ranks") == run["ranks"]
            and run.get("pstream_nodes") == run["nodes"]
        )
        return (
            run["solver_steps_sequence_valid"]
            and run["solver_end_present"]
            and run["coefficient_steps_valid"]
            and _prep_ok(run)
            and rank_ok
            and pbs_ok
        )

    reference_columns = _require_list(reference_payload.get("columns"), "reference coefficient columns")
    if len(reference_columns) != 13:
        raise ValueError("reference coefficient comparison must have 13 columns")
    presentation_reference_runs = _require_list(
        reference_payload.get("presentation_runs"), "reference presentation runs"
    )
    reference_runs = _require_list(reference_payload.get("reference_runs"), "reference baseline runs")
    reference_by_nodes = {}
    for ref in reference_runs:
        ref = _require_dict(ref, "reference run")
        nodes = _require_int(ref, "nodes", "reference run")
        if nodes in reference_by_nodes:
            raise ValueError("duplicate reference node count")
        reference_by_nodes[nodes] = ref
    for required_node in (1, 2, 4):
        if required_node not in reference_by_nodes:
            raise ValueError("missing reference run for node count")
    reference_comparisons = []
    for presentation in sorted(
        presentation_reference_runs, key=lambda item: (item.get("nodes", 0), item.get("name", ""))
    ):
        presentation = _require_dict(presentation, "presentation run")
        nodes = _require_int(presentation, "nodes", "presentation run")
        steps = _require_int(presentation, "steps", "presentation run")
        _require_str(presentation, "name", "presentation run")
        rows = _require_list(presentation.get("rows"), "presentation rows")
        ref = reference_by_nodes[nodes]
        ref_steps = _require_int(ref, "steps", "reference run")
        ref_rows = _require_list(ref.get("rows"), "reference rows")
        if steps != ref_steps or len(rows) != steps or len(ref_rows) != ref_steps:
            raise ValueError("reference row count mismatch")
        max_by_column = {name: 0.0 for name in reference_columns}
        row_exact = True
        for p_row, r_row in zip(rows, ref_rows):
            if not isinstance(p_row, list) or not isinstance(r_row, list):
                raise ValueError("reference matrix row must be a list")
            if len(p_row) != len(reference_columns) or len(r_row) != len(reference_columns):
                raise ValueError("reference matrix row width mismatch")
            if p_row != r_row:
                row_exact = False
            for column, p_value, r_value in zip(reference_columns, p_row, r_row):
                p_num = _number(p_value, "presentation coefficient")
                r_num = _number(r_value, "reference coefficient")
                delta = abs(p_num - r_num)
                if delta > max_by_column[column]:
                    max_by_column[column] = delta
        max_overall = max(max_by_column.values()) if max_by_column else 0.0
        reference_comparisons.append(
            {
                "nodes": nodes,
                "steps": steps,
                "presentation_name": presentation["name"],
                "reference_name": _require_str(ref, "name", "reference run"),
                "rows_compared": steps,
                "columns_compared": len(reference_columns),
                "max_abs_delta_overall": max_overall,
                "max_abs_delta_by_column": max_by_column,
                "all_rows_exact": row_exact,
                "all_values_exact": max_overall == 0.0,
            }
        )
    reference_totals = {
        "columns": list(reference_columns),
        "columns_compared": len(reference_columns),
        "rows_compared": sum(item["rows_compared"] for item in reference_comparisons),
        "max_abs_delta_overall": max(
            (item["max_abs_delta_overall"] for item in reference_comparisons), default=0.0
        ),
        "all_values_exact": all(item["all_values_exact"] for item in reference_comparisons),
        "comparisons": reference_comparisons,
    }
    four_identity_payload = _require_dict(
        reference_payload.get("four_node_variant_identity"), "four_node_variant_identity"
    )
    four_runs_payload = _require_list(
        four_identity_payload.get("runs"), "four_node_variant_identity.runs"
    )
    aspire_by_name = {run["name"]: run for run in aspire_runs}
    four_hashes = set()
    for entry in four_runs_payload:
        entry = _require_dict(entry, "four-node variant")
        name = _require_str(entry, "name", "four-node variant")
        digest = _require_str(entry, "full_13_column_sha256", "four-node variant")
        if name not in aspire_by_name or aspire_by_name[name]["nodes"] != 4:
            raise ValueError("four-node variant name mismatch")
        if aspire_by_name[name].get("full_13_column_sha256") != digest:
            raise ValueError("four-node variant coefficient hash mismatch")
        four_hashes.add(digest)
    if four_identity_payload.get("n") != len(four_runs_payload):
        raise ValueError("four-node variant count mismatch")
    four_identity = {
        "n": len(four_runs_payload),
        "run_names": sorted(entry["name"] for entry in four_runs_payload),
        "distinct_full_13_column_sha256": sorted(four_hashes),
        "all_full_13_column_hashes_identical": len(four_hashes) == 1 and bool(four_runs_payload),
    }
    aspire_validation = {
        "all_steps_and_end_valid": all(
            run["solver_steps_sequence_valid"] and run["solver_end_present"] for run in aspire_runs
        ),
        "all_coefficient_steps_valid": all(run["coefficient_steps_valid"] for run in aspire_runs),
        "all_prep_end_valid": all(_prep_ok(run) for run in aspire_runs),
        "all_rank_counts_consistent": all(
            run.get("rank_count_logged") == run["ranks"]
            and run.get("pstream_ranks") == run["ranks"]
            and run.get("pstream_nodes") == run["nodes"]
            for run in aspire_runs
        ),
        "all_pbs_completion_markers_valid": all(
            isinstance(run.get("pbs_output"), dict)
            and run["pbs_output"].get("exit_code_zero") is True
            and run["pbs_output"].get("completion_marker") is True
            and run["pbs_output"].get("probe_finalize_ranks") == run["ranks"]
            for run in aspire_runs
        ),
        "pbs_coefficient_checks_verified": sum(
            1
            for run in aspire_runs
            if isinstance(run.get("pbs_output"), dict)
            and run["pbs_output"].get("coefficient_check_matches") is True
        ),
        "pbs_coefficient_checks_absent": sum(
            1
            for run in aspire_runs
            if isinstance(run.get("pbs_output"), dict)
            and run["pbs_output"].get("coefficient_check_matches") is None
        ),
        "all_13_column_reference_values_exact": reference_totals["all_values_exact"],
        "all_four_node_coefficient_hashes_identical": four_identity[
            "all_full_13_column_hashes_identical"
        ],
        "all_executions_complete": all(aspire_execution_complete(run) for run in aspire_runs),
        "pbs_coefficient_checks_failed": sum(
            run["pbs_output"].get("coefficient_check_matches") is False for run in aspire_runs
        ),
    }

    # BTC baselines.
    btc_by_profile_nodes = {}
    for run in btc_runs:
        key = (run["profile"], run["nodes"])
        if key in btc_by_profile_nodes:
            raise ValueError(f"Duplicate organizer reference: {key}")
        btc_by_profile_nodes[key] = run

    def btc_summary(profile: str, nodes: int):
        run = btc_by_profile_nodes.get((profile, nodes))
        if run is None:
            return None
        return {
            "name": run["name"],
            "nodes": run["nodes"],
            "ranks": run["ranks"],
            "steps": run["steps"],
            "average_s": run["average_s"],
            "endpoint_Cd": run["endpoint_Cd"],
        }

    btc_baselines = {
        "scotch_default": {str(node): btc_summary("scotch_default", node) for node in (1, 2, 4)},
        "scotch_xrc_disabled": {str(node): btc_summary("scotch_xrc_disabled", node) for node in (2, 4)},
        "scotch_srx_disabled": {str(node): btc_summary("scotch_srx_disabled", node) for node in (2, 4)},
    }
    btc_condition_checks = {}
    for profile, node in (
        ("scotch_xrc_disabled", 2),
        ("scotch_xrc_disabled", 4),
        ("scotch_srx_disabled", 2),
        ("scotch_srx_disabled", 4),
    ):
        candidate = btc_by_profile_nodes.get((profile, node))
        baseline = btc_by_profile_nodes.get(("scotch_default", node))
        if candidate is not None and baseline is not None:
            btc_condition_checks[f"{profile}_node{node}_Cd_history_matches_default"] = (
                candidate["coefficient_history"] == baseline["coefficient_history"]
            )

    def baseline_comparison_table(baseline_profile: str) -> dict:
        table = {}
        for node in (1, 2, 4):
            baseline = btc_by_profile_nodes.get((baseline_profile, node))
            if baseline is None:
                continue
            node_key = str(node)
            profile_rows = {}
            for profile, stats in profile_stats.items():
                if stats["nodes"] != node:
                    continue
                profile_rows[profile] = {
                    "baseline_average_s": baseline["average_s"],
                    "team_median_s": stats["median_s"],
                    "team_min_s": stats["min_s"],
                    "median_relative_difference_percent": signed_relative_difference_percent(
                        stats["median_s"], baseline["average_s"]
                    ),
                    "min_relative_difference_percent": signed_relative_difference_percent(
                        stats["min_s"], baseline["average_s"]
                    ),
                    "median_time_reduction_percent": (
                        (baseline["average_s"] - stats["median_s"]) / baseline["average_s"] * 100.0
                    ),
                    "min_time_reduction_percent": (
                        (baseline["average_s"] - stats["min_s"]) / baseline["average_s"] * 100.0
                    ),
                }
            selected = selected_by_node.get(node_key)
            selected_row = None
            if selected is not None:
                selected_row = {
                    "name": selected["name"],
                    "average_s": selected["average_s"],
                    "relative_difference_percent": signed_relative_difference_percent(
                        selected["average_s"], baseline["average_s"]
                    ),
                    "time_reduction_percent": (
                        (baseline["average_s"] - selected["average_s"]) / baseline["average_s"] * 100.0
                    ),
                }
            table[node_key] = {
                "baseline_average_s": baseline["average_s"],
                "baseline_endpoint_Cd": baseline["endpoint_Cd"],
                "profiles": profile_rows,
                "selected_scale": selected_row,
            }
        return table

    aspire_comparisons = {
        "published_scotch_default": baseline_comparison_table("scotch_default"),
        "published_scotch_xrc_disabled": baseline_comparison_table("scotch_xrc_disabled"),
        "published_scotch_srx_disabled": baseline_comparison_table("scotch_srx_disabled"),
    }

    # Gadi Basic.
    gadi_by_name = {run["name"]: run for run in gadi_runs}
    gadi_groups: dict[str, list[dict]] = {}
    for run in sorted(gadi_runs, key=lambda item: item["name"]):
        elapsed = run["wall_seconds_from_step_2"]
        if len(elapsed) != run["steps"] - 1 or not math.isclose(
            statistics.fmean(elapsed), run["average_s"], rel_tol=1e-9
        ):
            raise ValueError(f"{run['name']}: measured steps disagree with printed time")
        key = f"node{run['nodes']}_{run['binding_requested']}"
        gadi_groups.setdefault(key, []).append(run)
    gadi_distributions = {}
    for key, runs in sorted(gadi_groups.items()):
        stats = _dist([run["average_s"] for run in runs])
        gadi_distributions[key] = {
            "n": stats["n"],
            "min_s": stats["min"],
            "median_s": stats["median"],
            "max_s": stats["max"],
            "mean_s": stats["mean"],
            "runs": [run["name"] for run in runs],
        }
    binding_contrast = None
    if "basic_stock_core_node4" in gadi_by_name and "basic_stock_unbound_node4" in gadi_by_name:
        core = gadi_by_name["basic_stock_core_node4"]
        none = gadi_by_name["basic_stock_unbound_node4"]
        cd_compare = compare_cd_histories(
            core["coefficient_history"], none["coefficient_history"], CD_THRESHOLD_PERCENT
        )
        solve_compare = compare_solve_sequences(core["solve_sequence"], none["solve_sequence"])
        unbound_steps = none["wall_seconds_from_step_2"]
        bound_steps = core["wall_seconds_from_step_2"]
        peak = unbound_steps.index(max(unbound_steps))
        total_gap = math.fsum(unbound_steps) - math.fsum(bound_steps)
        binding_contrast = {
            "baseline_name": core["name"],
            "total_unbound_minus_core_s": total_gap,
            "slowest_unbound_step": peak + 2,
            "unbound_at_peak_s": unbound_steps[peak],
            "core_at_same_step_s": bound_steps[peak],
            "peak_share_of_gap_pct": (
                100 * (unbound_steps[peak] - bound_steps[peak]) / total_gap if total_gap else None
            ),
            "contrast_name": none["name"],
            "baseline_average_s": core["average_s"],
            "contrast_average_s": none["average_s"],
            "core_time_reduction_vs_unbound_percent": (
                (none["average_s"] - core["average_s"]) / none["average_s"] * 100.0
            ),
            "unbound_slowdown_vs_core_percent": (
                (none["average_s"] - core["average_s"]) / core["average_s"] * 100.0
            ),
            "endpoint_Cd_relative_percent": cd_compare["endpoint_Cd_relative_percent"],
            "max_history_Cd_relative_percent": cd_compare["max_history_Cd_relative_percent"],
            "max_history_step": cd_compare["max_history_step"],
            "solve_iterations_match": solve_compare["iterations_match"],
            "nodes_match": core["nodes"] == none["nodes"],
            "ranks_match": core["ranks"] == none["ranks"],
            "steps_match": core["steps"] == none["steps"],
            "scope": "one ordered screening contrast within one allocation; not replicated confirmation",
        }
    gadi_validation = {
        "all_steps_and_end_valid": all(
            run["solver_steps_sequence_valid"] and run["solver_end_present"] for run in gadi_runs
        ),
        "all_coefficient_steps_valid": all(run["coefficient_steps_valid"] for run in gadi_runs),
        "all_prep_end_valid": all(_prep_ok(run) for run in gadi_runs),
        "all_rank_counts_consistent": all(
            run.get("rank_count_logged") == run["ranks"]
            and run.get("pstream_ranks") == run["ranks"]
            and run.get("pstream_nodes") == run["nodes"]
            for run in gadi_runs
        ),
        "all_binding_evidence_valid": all(_binding_ok(run) for run in gadi_runs),
        "all_solve_sequences_complete": all(
            run.get("solve_sequence", {}).get("complete") is True for run in gadi_runs
        ),
    }

    # GAMG comparisons against same-platform Basic.
    gamg_comparisons = []
    for candidate in sorted(gamg_runs, key=lambda item: item["nodes"]):
        baseline_name = candidate.get("baseline_name")
        if baseline_name not in gadi_by_name:
            raise ValueError(f"missing GAMG baseline {baseline_name}")
        baseline = gadi_by_name[baseline_name]
        cd_compare = compare_cd_histories(
            baseline["coefficient_history"], candidate["coefficient_history"], CD_THRESHOLD_PERCENT
        )
        solve_compare = compare_solve_sequences(baseline["solve_sequence"], candidate["solve_sequence"])
        activation = _require_dict(candidate.get("activation"), "gamg activation")
        input_conditions = _require_dict(candidate.get("input_conditions"), "gamg input conditions")
        activation_ok = (
            activation.get("activated") is True
            and activation.get("print_prefix_observed") is True
            and activation.get("debug_switch_observed") is True
            and activation.get("all_member_lists_disjoint_and_complete") is True
            and activation.get("masters_observed") == list(range(0, candidate["ranks"], 104))
            and activation.get("group_sizes_observed") == [104]
        )
        conditions = {
            "nodes_match": baseline["nodes"] == candidate["nodes"],
            "ranks_match": baseline["ranks"] == candidate["ranks"],
            "steps_match": baseline["steps"] == candidate["steps"],
            "baseline_and_candidate_end_present": (
                baseline["solver_end_present"] and candidate["solver_end_present"]
            ),
            "baseline_and_candidate_step_sequences_valid": (
                baseline["solver_steps_sequence_valid"] and candidate["solver_steps_sequence_valid"]
            ),
            "baseline_and_candidate_prep_end_valid": _prep_ok(baseline) and _prep_ok(candidate),
            "coefficient_row_counts_match_steps": (
                baseline["coefficient_rows"] == baseline["steps"]
                and candidate["coefficient_rows"] == candidate["steps"]
            ),
            "solve_iteration_sequence_identical": (
                solve_compare["field_order_match"]
                and solve_compare["lengths_match"]
                and solve_compare["iterations_match"]
            ),
            "activation_observed": activation_ok,
            "binding_rank_reports_complete": _binding_ok(baseline) and _binding_ok(candidate),
            "system_inputs_identical_except_solver_agglomeration": (
                input_conditions.get("all_system_files_identical_except_solver_settings") is True
                and input_conditions.get("solver_settings_only_add_agglomeration") is True
            ),
        }
        base_avg = baseline["average_s"]
        cand_avg = candidate["average_s"]
        gamg_comparisons.append(
            {
                "nodes": candidate["nodes"],
                "ranks": candidate["ranks"],
                "steps": candidate["steps"],
                "baseline_name": baseline["name"],
                "candidate_name": candidate["name"],
                "baseline_average_s": base_avg,
                "candidate_average_s": cand_avg,
                "time_relative_difference_percent": ((cand_avg - base_avg) / base_avg * 100.0),
                "time_reduction_vs_baseline_percent": ((base_avg - cand_avg) / base_avg * 100.0),
                "rows_compared": cd_compare["rows_compared"],
                "cd_deviations_pct": cd_compare["cd_deviations_pct"],
                "baseline_endpoint_Cd": baseline["endpoint_Cd"],
                "candidate_endpoint_Cd": candidate["endpoint_Cd"],
                "endpoint_Cd_signed_delta": cd_compare["endpoint_Cd_signed_delta"],
                "endpoint_Cd_relative_percent": cd_compare["endpoint_Cd_relative_percent"],
                "max_history_Cd_relative_percent": cd_compare["max_history_Cd_relative_percent"],
                "max_history_step": cd_compare["max_history_step"],
                "rows_within_0_5_percent": cd_compare["rows_within_threshold"],
                "rows_outside_0_5_percent": cd_compare["rows_outside_threshold"],
                "endpoint_within_0_5_percent": cd_compare["endpoint_within_threshold"],
                "history_within_0_5_percent": cd_compare["history_within_threshold"],
                "cd_values_equal": cd_compare["cd_values_equal"],
                "solve_iterations_match": solve_compare["iterations_match"],
                "solve_sequence_matches": (
                    solve_compare["field_order_match"]
                    and solve_compare["lengths_match"]
                    and solve_compare["iterations_match"]
                ),
                "residual_max_abs_delta": solve_compare["residual_max_abs_delta"],
                "activation": activation,
                "input_conditions": input_conditions,
                "solver_checks": conditions,
            }
        )
    gamg_rows_total = sum(item["rows_compared"] for item in gamg_comparisons)
    overall_max = (
        max(
            gamg_comparisons,
            key=lambda item: item["max_history_Cd_relative_percent"],
        )
        if gamg_comparisons
        else None
    )
    gamg_totals = {
        "rows_compared": gamg_rows_total,
        "all_endpoint_within_0_5_percent": all(
            item["endpoint_within_0_5_percent"] for item in gamg_comparisons
        ),
        "all_history_within_0_5_percent": all(
            item["history_within_0_5_percent"] for item in gamg_comparisons
        ),
        "all_solve_iteration_sequences_identical": all(
            item["solve_sequence_matches"] for item in gamg_comparisons
        ),
        "all_activation_observed": all(item["activation"]["activated"] for item in gamg_comparisons),
        "all_solver_checks_passed": all(
            all(item["solver_checks"].values()) for item in gamg_comparisons
        ),
        "timing_limit": "Separate allocations, candidate diagnostic logging and one pair per scale; no allocation-matched repeats.",
        "max_history_Cd_relative_percent_overall": (
            overall_max["max_history_Cd_relative_percent"] if overall_max else None
        ),
        "max_history_relative_overall_nodes": overall_max["nodes"] if overall_max else None,
        "max_history_relative_overall_step": overall_max["max_history_step"] if overall_max else None,
        "any_observed_lower_time": any(
            item["time_relative_difference_percent"] < 0 for item in gamg_comparisons
        ),
    }
    gamg_validation = {
        "all_steps_and_end_valid": all(
            run["solver_steps_sequence_valid"] and run["solver_end_present"] for run in gamg_runs
        ),
        "all_coefficient_steps_valid": all(run["coefficient_steps_valid"] for run in gamg_runs),
        "all_prep_end_valid": all(_prep_ok(run) for run in gamg_runs),
        "all_rank_counts_consistent": all(
            run.get("rank_count_logged") == run["ranks"]
            and run.get("pstream_ranks") == run["ranks"]
            and run.get("pstream_nodes") == run["nodes"]
            for run in gamg_runs
        ),
        "all_binding_evidence_valid": all(_binding_ok(run) for run in gamg_runs),
        "all_solve_sequences_complete": all(
            run.get("solve_sequence", {}).get("complete") is True for run in gamg_runs
        ),
        "all_activation_observed": all(
            run.get("activation", {}).get("activated") is True for run in gamg_runs
        ),
    }

    aspire_run_summaries = [
        {
            "name": run["name"],
            "profile": run["profile"],
            "nodes": run["nodes"],
            "ranks": run["ranks"],
            "steps": run["steps"],
            "average_s": run["average_s"],
            "endpoint_Cd": run["endpoint_Cd"],
            "selected_for_scale": bool(run.get("selected_for_scale") is True),
            "pbs_coefficient_check": run["pbs_output"].get("coefficient_check_matches"),
            "solver_steps_sequence_valid": run["solver_steps_sequence_valid"],
            "solver_end_present": run["solver_end_present"],
            "coefficient_steps_valid": run["coefficient_steps_valid"],
            "prep_end_valid": _prep_ok(run),
        }
        for run in sorted(aspire_runs, key=lambda item: (item["nodes"], item["name"]))
    ]
    gadi_core_baselines = {}
    for run in sorted(gadi_runs, key=lambda item: (item["nodes"], item["name"])):
        if run["binding_requested"] == "core":
            gadi_core_baselines[str(run["nodes"])] = {
                "name": run["name"],
                "nodes": run["nodes"],
                "ranks": run["ranks"],
                "steps": run["steps"],
                "average_s": run["average_s"],
                "endpoint_Cd": run["endpoint_Cd"],
            }
    top_baselines = {
        "aspire_published_scotch_default": {
            node: btc_summary("scotch_default", int(node)) for node in ("1", "2", "4")
        },
        "aspire_published_scotch_xrc_disabled": {
            node: btc_summary("scotch_xrc_disabled", int(node)) for node in ("2", "4")
        },
        "aspire_published_scotch_srx_disabled": {
            node: btc_summary("scotch_srx_disabled", int(node)) for node in ("2", "4")
        },
        "gadi_stock_core": gadi_core_baselines,
    }
    all_validation = {
        "aspire": aspire_validation,
        "gadi_basic": gadi_validation,
        "gamg": gamg_validation,
    }

    return {
        "schema_version": 1,
        "baselines": top_baselines,
        "counts": {
            "aspire_runs": len(aspire_runs),
            "aspire_profiles": len(profile_stats),
            "aspire_selected_scales": len(selected_runs),
            "btc_baseline_runs": len(btc_runs),
            "gadi_basic_runs": len(gadi_runs),
            "gamg_runs": len(gamg_runs),
            "aspire_reference_rows": reference_totals["rows_compared"],
            "aspire_reference_columns": reference_totals["columns_compared"],
            "four_node_variant_files": four_identity["n"],
            "gamg_rows_compared": gamg_rows_total,
            "total_cd_history_rows": sum(
                len(run["coefficient_history"]) for run in aspire_runs + btc_runs + gadi_runs + gamg_runs
            ),
        },
        "aspire": {
            "platform": "aspire2a",
            "runs": aspire_run_summaries,
            "profiles": profile_stats,
            "matched_reorder1_scales": selected_by_node,
            "presentation_fastest_scales": presentation_fastest,
            "btc_baselines": btc_baselines,
            "btc_condition_checks": btc_condition_checks,
            "baseline_comparisons": aspire_comparisons,
            "reference_13_column_comparison": reference_totals,
            "four_node_variant_identity": four_identity,
            "validation": aspire_validation,
        },
        "gadi_basic": {
            "platform": "gadi",
            "baseline_core": gadi_core_baselines,
            "distributions": gadi_distributions,
            "runs": [
                {
                    "name": run["name"],
                    "nodes": run["nodes"],
                    "ranks": run["ranks"],
                    "steps": run["steps"],
                    "binding_requested": run["binding_requested"],
                    "average_s": run["average_s"],
                    "median_step_s": statistics.median(run["wall_seconds_from_step_2"]),
                    "step_population_sd_s": statistics.pstdev(run["wall_seconds_from_step_2"]),
                    "endpoint_Cd": run["endpoint_Cd"],
                    "binding_evidence": run["binding_evidence"],
                    "solve_sequence_complete": run["solve_sequence"]["complete"],
                }
                for run in sorted(gadi_runs, key=lambda item: (item["nodes"], item["binding_requested"]))
            ],
            "binding_contrast_node4": binding_contrast,
            "partition": partition_stats(
                loaded["gadi_partition.json"], gadi_by_name["basic_stock_core_node4"]
            ),
            "validation": gadi_validation,
        },
        "gamg": {
            "platform": "gadi",
            "baseline_threshold_percent": CD_THRESHOLD_PERCENT,
            "comparisons": gamg_comparisons,
            "totals": gamg_totals,
            "validation": gamg_validation,
        },
        "validation": all_validation,
    }
