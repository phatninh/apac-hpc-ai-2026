"""Read, validate and dry-plan normalized deployment profiles.

The module only reads JSON profiles and returns argument vectors, phase order,
resource requests and configuration deltas. It never invokes a shell, starts a
process, contacts a site or writes a file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "apac-engineering-profile-v1"
ANALYSIS_SCHEMA = "apac-engineering-profile-analysis-v1"
DEFAULT_DATA = Path(__file__).resolve().parent / "data"

STAGE_ARGV = {
    "decompose": ["decomposePar", "-constant"],
    "restore": ["restore0Dir", "-processor"],
    "renumber": ["renumberMesh", "-constant", "-overwrite", "-parallel"],
    "potential": ["potentialFoam", "-initialiseUBCs", "-parallel"],
    "boundary": ["applyBoundaryLayer", "-ybl", "0.0450244", "-parallel"],
    "solver": ["simpleFoam", "-parallel"],
}
REQUIRED_STAGES = ["decompose", "restore", "renumber", "potential", "boundary", "solver"]
STAGE_SCOPE = {
    "decompose": "preparation",
    "restore": "preparation",
    "renumber": "case",
    "potential": "case",
    "boundary": "case",
    "solver": "case",
}
STAGE_PARALLEL = {
    "decompose": False,
    "restore": False,
    "renumber": True,
    "potential": True,
    "boundary": True,
    "solver": True,
}
WORKER_EXTRA_FLAGS = ("--chunked-prefill-size", "--max-prefill-tokens")
CASE_EDIT_KEYS = {
    ("system/include/caseDefinition", "nCores"),
    ("system/include/caseDefinition", "decompositionMethod"),
    ("system/include/caseDefinition", "nHierarchical"),
    ("system/controlDict.noWrite", "endTime"),
    ("system/decomposeParDict", "order"),
}
REQUIRED_CASE_EDITS = {
    ("system/include/caseDefinition", "nCores"),
    ("system/include/caseDefinition", "decompositionMethod"),
    ("system/controlDict.noWrite", "endTime"),
}
REQUIRED_COPIES = [
    {"from": "system/controlDict.noWrite", "to": "system/controlDict"},
    {"from": "system/fvSolution.fixedIter", "to": "system/fvSolution"},
]


class ProfileError(ValueError):
    """Raised when a profile fails validation."""

    def __init__(self, name: str, errors: list[str]):
        self.name = name
        self.errors = errors
        super().__init__(f"{name}: " + "; ".join(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _pos_int(value: Any) -> bool:
    return _is_int(value) and value > 0


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_profiles(data: Path) -> dict[str, dict[str, Any]]:
    """Load every top-level JSON profile keyed by filename stem."""
    directory = Path(data)
    if not directory.is_dir():
        raise ValueError(f"data directory does not exist: {directory}")
    profiles: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        value = _load_json(path)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name} does not contain a JSON object")
        profiles[path.stem] = value
    if not profiles:
        raise ValueError(f"no JSON profiles found in {directory}")
    return profiles


def _parse_flag_pairs(args: list[str], allowed: tuple[str, ...]) -> tuple[dict[str, str], list[str]]:
    parsed: dict[str, str] = {}
    errors: list[str] = []
    if len(args) % 2:
        errors.append("extra_args must contain flag/value pairs")
        return parsed, errors
    for index in range(0, len(args), 2):
        flag, value = args[index], args[index + 1]
        if flag not in allowed:
            errors.append(f"extra_args contains unsupported flag {flag!r}")
        elif flag in parsed:
            errors.append(f"extra_args repeats flag {flag!r}")
        else:
            parsed[flag] = value
    return parsed, errors


def validate_profile(profile: dict[str, Any], known_profiles: dict[str, Any] | None = None) -> list[str]:
    """Return a list of human-readable validation errors; empty means valid."""
    errors: list[str] = []
    if not isinstance(profile, dict):
        return ["profile must be a JSON object"]
    name = profile.get("name")
    if not _nonempty_str(name):
        errors.append("name must be a non-empty string")
    elif (
        any(not (char.islower() or char.isdigit() or char == "-") for char in name)
        or name.startswith("-")
        or name.endswith("-")
    ):
        errors.append("name must be lowercase letters, digits and hyphens")
    if profile.get("schema") != SCHEMA:
        errors.append(f"schema must equal {SCHEMA!r}")
    for key in ("title", "description", "platform"):
        if not _nonempty_str(profile.get(key)):
            errors.append(f"{key} must be a non-empty string")
    kind = profile.get("kind")
    if kind not in ("inference_deployment", "openfoam_batch"):
        errors.append("kind must be 'inference_deployment' or 'openfoam_batch'")
        return errors
    if not isinstance(profile.get("prerequisites"), list) or not profile["prerequisites"]:
        errors.append("prerequisites must be a non-empty list")
    else:
        seen_prereq: set[str] = set()
        for index, item in enumerate(profile["prerequisites"]):
            if (
                not isinstance(item, dict)
                or not _nonempty_str(item.get("id"))
                or not _nonempty_str(item.get("requirement"))
            ):
                errors.append(f"prerequisites[{index}] needs non-empty id and requirement strings")
            elif item["id"] in seen_prereq:
                errors.append(f"duplicate prerequisite id {item['id']!r}")
            else:
                seen_prereq.add(item["id"])
    if not isinstance(profile.get("postconditions"), list) or not profile["postconditions"]:
        errors.append("postconditions must be a non-empty list of strings")
    elif not all(_nonempty_str(item) for item in profile["postconditions"]):
        errors.append("postconditions must contain only non-empty strings")
    reference = profile.get("reference_profile")
    if reference is not None:
        if not _nonempty_str(reference):
            errors.append("reference_profile must be null or a profile name")
        elif reference == name:
            errors.append("reference_profile must not refer to the profile itself")
        elif known_profiles is not None and reference not in known_profiles:
            errors.append(f"reference_profile {reference!r} is not present in the data directory")
    if kind == "inference_deployment":
        _validate_ai(profile, errors)
    else:
        _validate_hpc(profile, errors)
    return errors


def _validate_ai(profile: dict[str, Any], errors: list[str]) -> None:
    res = profile.get("resources")
    if not isinstance(res, dict):
        errors.append("resources must be an object")
        return
    for key in ("nodes", "cpus_per_node", "gpus_per_node"):
        if not _pos_int(res.get(key)):
            errors.append(f"resources.{key} must be a positive integer")
    for key in ("memory_gb_per_node", "walltime_seconds"):
        if not _is_num(res.get(key)) or res[key] <= 0:
            errors.append(f"resources.{key} must be a positive finite number")
    if not _nonempty_str(res.get("placement")):
        errors.append("resources.placement must be a non-empty string")
    nodes = res.get("nodes")
    gpus_per_node = res.get("gpus_per_node")
    if not (_pos_int(nodes) and _pos_int(gpus_per_node)):
        return
    if (nodes, gpus_per_node) != (2, 8):
        errors.append("The recorded deployment requires two eight-GPU nodes")
        return

    serving = profile.get("serving")
    if not isinstance(serving, dict):
        errors.append("serving must be an object")
        return
    container = serving.get("container")
    if (
        not isinstance(container, dict)
        or not _nonempty_str(container.get("engine"))
        or not _nonempty_str(container.get("name"))
    ):
        errors.append("serving.container needs engine and name")
    if not isinstance(serving.get("model_path"), str) or not serving["model_path"].startswith("@"):
        errors.append("serving.model_path must be a symbolic '@' token")
    for key in (
        "served_model_name",
        "disaggregation_transfer_backend",
        "host",
        "weight_precision",
        "kv_cache_precision",
    ):
        if not _nonempty_str(serving.get(key)):
            errors.append(f"serving.{key} must be a non-empty string")
    if not _pos_int(serving.get("context_length")):
        errors.append("serving.context_length must be a positive integer")
    mem = serving.get("mem_fraction_static")
    if not _is_num(mem) or not (0 < mem <= 1):
        errors.append("serving.mem_fraction_static must be in (0, 1]")
    if not isinstance(serving.get("trust_remote_code"), bool):
        errors.append("serving.trust_remote_code must be boolean")
    eff = serving.get("prefill_effective")
    if (
        not isinstance(eff, dict)
        or not _pos_int(eff.get("chunked_prefill_size"))
        or not _pos_int(eff.get("max_prefill_tokens"))
    ):
        errors.append(
            "serving.prefill_effective needs positive chunked_prefill_size and max_prefill_tokens"
        )
        eff = None
    env = serving.get("environment")
    required_env = [
        "CUDA_VISIBLE_DEVICES",
        "UCX_NET_DEVICES",
        "UCX_POSIX_USE_PROC_LINK",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TMPDIR",
    ]
    if not isinstance(env, dict):
        errors.append("serving.environment must be an object")
    else:
        for key in required_env:
            if not _nonempty_str(env.get(key)):
                errors.append(f"serving.environment.{key} must be a non-empty string")
        if env.get("CUDA_VISIBLE_DEVICES") != "{gpus}":
            errors.append("serving.environment.CUDA_VISIBLE_DEVICES must be the {gpus} template")

    workers = profile.get("workers")
    if not isinstance(workers, list) or not workers:
        errors.append("workers must be a non-empty list")
        return
    ids: set[str] = set()
    ports: set[int] = set()
    bootstraps: set[int] = set()
    assigned: dict[int, list[int]] = {node: [] for node in range(nodes)}
    prefill_count = 0
    decode_count = 0
    for index, worker in enumerate(workers):
        prefix = f"workers[{index}]"
        if not isinstance(worker, dict):
            errors.append(f"{prefix} must be an object")
            continue
        wid = worker.get("id")
        if not _nonempty_str(wid):
            errors.append(f"{prefix}.id must be a non-empty string")
        elif wid in ids:
            errors.append(f"duplicate worker id {wid!r}")
        else:
            ids.add(wid)
        mode = worker.get("mode")
        if mode not in ("prefill", "decode"):
            errors.append(f"{prefix}.mode must be 'prefill' or 'decode'")
        node = worker.get("node")
        if not _is_int(node) or not (0 <= node < nodes):
            errors.append(f"{prefix}.node is outside the allocated nodes")
            node = None
        gpus = worker.get("gpus")
        valid_gpus = isinstance(gpus, list) and bool(gpus) and all(_is_int(g) for g in gpus)
        if not valid_gpus:
            errors.append(f"{prefix}.gpus must be a non-empty integer list")
            gpus = []
        if len(set(gpus)) != len(gpus):
            errors.append(f"{prefix}.gpus contains a duplicate GPU")
        if any(not (0 <= g < gpus_per_node) for g in gpus):
            errors.append(f"{prefix}.gpus contains an index outside 0..{gpus_per_node - 1}")
        tp = worker.get("tensor_parallel")
        if not _pos_int(tp):
            errors.append(f"{prefix}.tensor_parallel must be a positive integer")
            tp = None
        elif valid_gpus and len(gpus) != tp:
            errors.append(f"{prefix} tensor_parallel {tp} does not match assigned GPU count {len(gpus)}")
        ep = worker.get("expert_parallel")
        if not _pos_int(ep):
            errors.append(f"{prefix}.expert_parallel must be a positive integer")
        elif tp is not None and (ep > tp or tp % ep):
            errors.append(f"{prefix} expert_parallel {ep} is incompatible with tensor_parallel {tp}")
        port = worker.get("port")
        if not _is_int(port) or not (1 <= port <= 65535):
            errors.append(f"{prefix}.port must be a port number")
        elif port in ports:
            errors.append(f"{prefix}.port {port} is duplicated")
        else:
            ports.add(port)
        bootstrap = worker.get("bootstrap_port")
        if mode == "prefill":
            prefill_count += 1
            if not _is_int(bootstrap) or not (1 <= bootstrap <= 65535):
                errors.append(f"{prefix}.bootstrap_port must be a port number for a prefill worker")
            elif bootstrap in bootstraps:
                errors.append(f"{prefix}.bootstrap_port {bootstrap} is duplicated")
            else:
                bootstraps.add(bootstrap)
            if worker.get("max_running_requests") is not None:
                errors.append(f"{prefix}.max_running_requests must be null for a prefill worker")
        elif mode == "decode":
            decode_count += 1
            if bootstrap is not None:
                errors.append(f"{prefix}.bootstrap_port must be null for a decode worker")
            mrr = worker.get("max_running_requests")
            if not _pos_int(mrr):
                errors.append(
                    f"{prefix}.max_running_requests must be a positive integer for a decode worker"
                )
        extra = worker.get("extra_args")
        if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
            errors.append(f"{prefix}.extra_args must be a list of strings")
            extra = []
        if mode == "decode" and extra:
            errors.append(f"{prefix}.extra_args must be empty for a decode worker")
        parsed, extra_errors = _parse_flag_pairs(extra, WORKER_EXTRA_FLAGS)
        errors.extend(f"{prefix}.extra_args: {message}" for message in extra_errors)
        for flag, value in parsed.items():
            if not value.isdigit() or int(value) <= 0:
                errors.append(f"{prefix}.extra_args {flag} must be a positive integer")
                continue
            if mode == "prefill" and eff is not None:
                target_key = (
                    "chunked_prefill_size" if flag == "--chunked-prefill-size" else "max_prefill_tokens"
                )
                if int(value) != eff.get(target_key):
                    errors.append(
                        f"{prefix}.extra_args {flag} disagrees with serving.prefill_effective.{target_key}"
                    )
        if node is not None and valid_gpus:
            for gpu in gpus:
                if gpu in assigned[node]:
                    errors.append(f"GPU overlap on node {node}: GPU {gpu} is assigned more than once")
                else:
                    assigned[node].append(gpu)
    if prefill_count == 0 or decode_count == 0:
        errors.append("PD deployment needs at least one prefill and one decode worker")
    for node, used in assigned.items():
        missing = sorted(set(range(gpus_per_node)) - set(used))
        if missing:
            errors.append(f"node {node} leaves GPUs unassigned: {missing}")
        if len(used) + len(missing) != gpus_per_node or len(used) != len(set(used)):
            errors.append(
                f"node {node} GPU assignment does not cover all {gpus_per_node} GPU slots exactly once"
            )

    router = profile.get("router")
    if not isinstance(router, dict):
        errors.append("router must be an object")
    else:
        if not _is_int(router.get("node")) or not (0 <= router["node"] < nodes):
            errors.append("router.node is outside the allocated nodes")
        if not _is_int(router.get("port")) or not (1 <= router["port"] <= 65535):
            errors.append("router.port must be a port number")
        elif router["port"] in ports or router["port"] in bootstraps:
            errors.append("router.port collides with a worker or bootstrap port")
        if router.get("executable") != ["python3", "-m", "sglang_router.launch_router"]:
            errors.append("router.executable must be the SGLang router module vector")
        if router.get("disaggregation") is not True:
            errors.append("router.disaggregation must be true")
        if not _nonempty_str(router.get("host")):
            errors.append("router.host must be a non-empty string")
        rc = router.get("container")
        if (
            not isinstance(rc, dict)
            or not _nonempty_str(rc.get("engine"))
            or not _nonempty_str(rc.get("name"))
        ):
            errors.append("router.container needs engine and name")

    benchmark = profile.get("benchmark")
    if not isinstance(benchmark, dict):
        errors.append("benchmark must be an object")
    else:
        _validate_benchmark(benchmark, errors)

    lifecycle = profile.get("lifecycle")
    if not isinstance(lifecycle, dict):
        errors.append("lifecycle must be an object")
    else:
        for key in ("managed_launch", "pair_warmup", "production_gateway_warmup", "artifact_acceptance"):
            if not isinstance(lifecycle.get(key), bool):
                errors.append(f"lifecycle.{key} must be boolean")
        if not lifecycle.get("managed_launch"):
            for key in ("pair_warmup", "production_gateway_warmup", "artifact_acceptance"):
                if lifecycle.get(key):
                    errors.append(f"lifecycle.{key} requires managed_launch")


def _validate_benchmark(benchmark: dict[str, Any], errors: list[str]) -> None:
    if benchmark.get("client") != "aiperf":
        errors.append("benchmark.client must be 'aiperf'")
    if not _nonempty_str(benchmark.get("version")):
        errors.append("benchmark.version must be a non-empty string")
    container = benchmark.get("container")
    if (
        not isinstance(container, dict)
        or not _nonempty_str(container.get("engine"))
        or not _nonempty_str(container.get("name"))
    ):
        errors.append("benchmark.container needs engine and name")
    if not isinstance(benchmark.get("url"), str) or not benchmark["url"].startswith("http://"):
        errors.append("benchmark.url must be an http URL")
    for key in (
        "endpoint_type",
        "endpoint",
        "model",
        "tokenizer",
        "header_accept",
        "api_key",
        "cache_bust",
        "ui",
    ):
        if not _nonempty_str(benchmark.get(key)):
            errors.append(f"benchmark.{key} must be a non-empty string")
    for key in ("streaming", "closed_loop"):
        if benchmark.get(key) is not True:
            errors.append(f"benchmark.{key} must be true")
    concurrency = benchmark.get("concurrency")
    if not _pos_int(concurrency):
        errors.append("benchmark.concurrency must be a positive integer")
    if benchmark.get("workers_max") != concurrency:
        errors.append("benchmark.workers_max must equal benchmark.concurrency")
    fixed = {
        "endpoint": "/v1/chat/completions",
        "endpoint_type": "chat",
        "warmup_duration_seconds": 60,
        "benchmark_duration_seconds": 120,
        "benchmark_grace_period_seconds": 30,
        "random_seed": 2026,
        "synthetic_input_tokens_mean": 4000,
        "synthetic_input_tokens_stddev": 0,
        "output_tokens_mean": 200,
        "output_tokens_stddev": 0,
        "num_dataset_entries": 12800,
        "cache_bust": "first_turn_prefix",
        "min_good_request_fraction": 0.90,
        "goodput": {"time_to_first_token_ms": 3000, "inter_token_latency_ms": 20},
        "extra_inputs": [
            "min_tokens:200",
            "max_tokens:200",
            "ignore_eos:true",
            "temperature:0.0",
            "repetition_penalty:1.0",
        ],
        "tokenizer": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "api_key": "NOT_USED",
        "ui": "simple",
        "header_accept": "text/event-stream",
    }
    for key, target in fixed.items():
        if benchmark.get(key) != target or isinstance(benchmark.get(key), bool):
            errors.append(f"benchmark.{key} differs from the fixed workload")


def _validate_hpc(profile: dict[str, Any], errors: list[str]) -> None:
    variant = profile.get("variant")
    if variant not in ("stock", "agglomerator"):
        errors.append("variant must be 'stock' or 'agglomerator'")
    res = profile.get("resources")
    if not isinstance(res, dict):
        errors.append("resources must be an object")
        return
    for key in ("work_nodes", "ranks_per_node", "ranks", "cpus_per_node", "steps"):
        if not _pos_int(res.get(key)):
            errors.append(f"resources.{key} must be a positive integer")
    if not all(
        _pos_int(res.get(k)) for k in ("work_nodes", "ranks_per_node", "ranks", "cpus_per_node", "steps")
    ):
        return
    if res["steps"] != {1: 40, 2: 80, 4: 150}.get(res["work_nodes"]):
        errors.append("steps must match the required 1/2/4-node horizons")
    if res["ranks"] != res["work_nodes"] * res["ranks_per_node"]:
        errors.append("resources.ranks must equal work_nodes * ranks_per_node")
    if res["cpus_per_node"] < res["ranks_per_node"]:
        errors.append("resources.cpus_per_node must be at least ranks_per_node")
    alloc = res.get("allocation")
    if not isinstance(alloc, dict):
        errors.append("resources.allocation must be an object")
        return
    for key in ("nodes", "cpus_per_node"):
        if not _pos_int(alloc.get(key)):
            errors.append(f"resources.allocation.{key} must be a positive integer")
    for key in ("memory_gb_per_node", "walltime_seconds"):
        if not _is_num(alloc.get(key)) or alloc[key] <= 0:
            errors.append(f"resources.allocation.{key} must be a positive finite number")
    if not _nonempty_str(alloc.get("placement")):
        errors.append("resources.allocation.placement must be a non-empty string")
    if not isinstance(alloc.get("shared_allocation"), bool):
        errors.append("resources.allocation.shared_allocation must be boolean")
    if _pos_int(alloc.get("nodes")):
        if alloc["nodes"] < res["work_nodes"]:
            errors.append("allocation nodes cannot be fewer than work_nodes")
        elif alloc["nodes"] > res["work_nodes"] and variant != "agglomerator":
            errors.append(
                "shared allocation across more nodes than work_nodes requires the agglomerator variant"
            )
    if _pos_int(alloc.get("cpus_per_node")) and alloc["cpus_per_node"] != res["cpus_per_node"]:
        errors.append("resources.allocation.cpus_per_node must equal resources.cpus_per_node")

    scope = profile.get("preparation_scope")
    if scope not in ("same_job", "prior_job"):
        errors.append("preparation_scope must be 'same_job' or 'prior_job'")

    runtime = profile.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("runtime must be an object")
        return
    if runtime.get("openfoam") != "v2512":
        errors.append("runtime.openfoam must be 'v2512'")
    if runtime.get("precision") != "IEEE double":
        errors.append("runtime.precision must be 'IEEE double'")
    if runtime.get("threads_per_rank") != 1:
        errors.append("runtime.threads_per_rank must be 1")
    mpi = runtime.get("mpi")
    if not isinstance(mpi, dict):
        errors.append("runtime.mpi must be an object")
        return
    if mpi.get("launcher") != "mpirun":
        errors.append("runtime.mpi.launcher must be 'mpirun'")
    if mpi.get("np") != res["ranks"]:
        errors.append("runtime.mpi.np must equal resources.ranks")
    flags = mpi.get("flags")
    if not isinstance(flags, list) or not all(isinstance(item, str) for item in flags):
        errors.append("runtime.mpi.flags must be a list of strings")
    env = mpi.get("environment")
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        errors.append("runtime.mpi.environment must be a string mapping")
    unset = mpi.get("unset")
    if not isinstance(unset, list) or not all(isinstance(item, str) for item in unset):
        errors.append("runtime.mpi.unset must be a list of strings")
    override = mpi.get("host_override")
    if override is not None:
        if (
            not isinstance(override, dict)
            or not _pos_int(override.get("hosts"))
            or not _pos_int(override.get("slots_per_host"))
        ):
            errors.append("runtime.mpi.host_override needs positive hosts and slots_per_host")
        else:
            if override["slots_per_host"] != res["ranks_per_node"]:
                errors.append("runtime.mpi.host_override.slots_per_host must equal ranks_per_node")
            if override["hosts"] * override["slots_per_host"] != res["ranks"]:
                errors.append("runtime.mpi.host_override host count does not match ranks")
            if _pos_int(alloc.get("nodes")) and override["hosts"] > alloc["nodes"]:
                errors.append("runtime.mpi.host_override uses more hosts than the allocation")

    decomp = profile.get("decomposition")
    if not isinstance(decomp, dict):
        errors.append("decomposition must be an object")
    else:
        method = decomp.get("method")
        if method not in ("scotch", "hierarchical"):
            errors.append("decomposition.method must be 'scotch' or 'hierarchical'")
        if decomp.get("order") != "xyz":
            errors.append("decomposition.order must be 'xyz'")
        layout = decomp.get("n_hierarchical")
        if not isinstance(layout, list) or len(layout) < 2 or not all(_pos_int(x) for x in layout):
            errors.append("decomposition.n_hierarchical must be a list of positive integers")
            layout = None
        elif method == "hierarchical":
            product = math.prod(layout)
            if product != res["ranks"]:
                errors.append("hierarchical decomposition layout product must equal resources.ranks")

    case_setup = profile.get("case_setup")
    if not isinstance(case_setup, dict):
        errors.append("case_setup must be an object")
    else:
        edits = case_setup.get("edits")
        if not isinstance(edits, list):
            errors.append("case_setup.edits must be a list")
        else:
            seen_edits: set[tuple[str, str]] = set()
            for index, edit in enumerate(edits):
                if not isinstance(edit, dict):
                    errors.append(f"case_setup.edits[{index}] must be an object")
                    continue
                pair = (edit.get("file"), edit.get("key"))
                value = edit.get("value")
                if pair not in CASE_EDIT_KEYS:
                    errors.append(f"case_setup.edits[{index}] is not a permitted case edit: {pair!r}")
                    continue
                if pair in seen_edits:
                    errors.append(f"case_setup.edits repeats {pair!r}")
                seen_edits.add(pair)
                expected = {
                    ("system/include/caseDefinition", "nCores"): str(res["ranks"]),
                    ("system/include/caseDefinition", "decompositionMethod"): decomp.get("method")
                    if isinstance(decomp, dict)
                    else None,
                    ("system/include/caseDefinition", "nHierarchical"): (
                        "(" + " ".join(str(x) for x in layout) + ")" if layout is not None else None
                    ),
                    ("system/controlDict.noWrite", "endTime"): str(res["steps"]),
                    ("system/decomposeParDict", "order"): decomp.get("order")
                    if isinstance(decomp, dict)
                    else None,
                }[pair]
                if value != expected:
                    errors.append(
                        f"case_setup.edits[{index}] {pair[1]} value {value!r} must equal {expected!r}"
                    )
            missing_edits = REQUIRED_CASE_EDITS - seen_edits
            if missing_edits:
                errors.append(f"case_setup.edits is missing required edits: {sorted(missing_edits)}")
        copies = case_setup.get("copies")
        if copies != REQUIRED_COPIES:
            errors.append("case_setup.copies must contain exactly the controlDict and fvSolution copies")

    delta = profile.get("dictionary_delta")
    solver_extra = profile.get("solver_extra_args")
    if not isinstance(solver_extra, list) or not all(isinstance(item, str) for item in solver_extra):
        errors.append("solver_extra_args must be a list of strings")
        solver_extra = []
    if variant == "stock":
        if delta is not None:
            errors.append("stock variant must have dictionary_delta null")
        if solver_extra:
            errors.append("stock variant must not add solver_extra_args")
    elif variant == "agglomerator":
        exact_delta = {
            "file": "system/fvSolution",
            "section": "solvers.p",
            "insert_after": "solver GAMG;",
            "applied_after_stage": "boundary",
            "applied_before_stage": "solver",
            "unchanged_during": ["renumber", "potential", "boundary"],
            "settings": [
                {"key": "processorAgglomerator", "value": "masterCoarsest"},
                {"key": "nProcessorsPerMaster", "value": str(res["ranks_per_node"])},
            ],
        }
        if delta != exact_delta:
            errors.append(
                "agglomerator dictionary_delta must contain only the two permitted solvers.p entries, applied after boundary and before solver"
            )
        if solver_extra != ["-debug-switch", "masterCoarsest=1"]:
            errors.append("agglomerator solver_extra_args must be ['-debug-switch', 'masterCoarsest=1']")

    stages = profile.get("stages")
    if not isinstance(stages, list) or not stages:
        errors.append("stages must be a non-empty list")
    else:
        stage_ids: list[str] = []
        for index, stage in enumerate(stages):
            if not isinstance(stage, dict):
                errors.append(f"stages[{index}] must be an object")
                continue
            sid = stage.get("id")
            if not _nonempty_str(sid):
                errors.append(f"stages[{index}].id must be a non-empty string")
                continue
            stage_ids.append(sid)
            argv = stage.get("argv")
            if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
                errors.append(f"stage {sid}: argv must be a non-empty list of strings")
                continue
            if sid in STAGE_ARGV:
                if argv != STAGE_ARGV[sid]:
                    errors.append(f"stage {sid}: argv must equal {STAGE_ARGV[sid]!r}")
                if stage.get("parallel") is not STAGE_PARALLEL[sid]:
                    errors.append(f"stage {sid}: parallel must be {STAGE_PARALLEL[sid]}")
                if stage.get("scope") != STAGE_SCOPE[sid]:
                    errors.append(f"stage {sid}: scope must be {STAGE_SCOPE[sid]!r}")
            elif sid == "transport_probe":
                if argv != ["./mpi_transport_probe"]:
                    errors.append("stage transport_probe: argv must be ['./mpi_transport_probe']")
                if stage.get("parallel") is not True:
                    errors.append("stage transport_probe: parallel must be true")
                if stage.get("scope") != "prelude":
                    errors.append("stage transport_probe: scope must be 'prelude'")
            else:
                errors.append(f"stage {sid!r} is not a permitted OpenFOAM case stage")
        if len(stage_ids) != len(set(stage_ids)):
            errors.append("stage ids must be unique")
        missing_stages = [sid for sid in REQUIRED_STAGES if sid not in stage_ids]
        if missing_stages:
            errors.append(f"stages missing required ids: {missing_stages}")
        else:
            order = {sid: stage_ids.index(sid) for sid in stage_ids}
            chain = ["decompose", "restore", "renumber", "potential", "boundary", "solver"]
            if "transport_probe" in order and order["transport_probe"] > order["decompose"]:
                errors.append("transport_probe must precede decompose")
            positions = [order[sid] for sid in chain]
            if positions != sorted(positions):
                errors.append(
                    "stage order must be decompose, restore, renumber, potential, boundary, solver"
                )


def _worker_argv(profile: dict[str, Any], worker: dict[str, Any]) -> list[str]:
    serving = profile["serving"]
    argv = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        serving["model_path"],
        "--served-model-name",
        serving["served_model_name"],
    ]
    if serving["trust_remote_code"]:
        argv.append("--trust-remote-code")
    argv.extend(
        [
            "--context-length",
            str(serving["context_length"]),
            "--tp-size",
            str(worker["tensor_parallel"]),
            "--mem-fraction-static",
            f"{serving['mem_fraction_static']:.2f}",
            "--disaggregation-mode",
            worker["mode"],
            "--disaggregation-transfer-backend",
            serving["disaggregation_transfer_backend"],
        ]
    )
    if worker["bootstrap_port"] is not None:
        argv.extend(["--disaggregation-bootstrap-port", str(worker["bootstrap_port"])])
    if worker["expert_parallel"] > 1:
        argv.extend(["--ep-size", str(worker["expert_parallel"])])
    if worker["max_running_requests"] is not None:
        argv.extend(["--max-running-requests", str(worker["max_running_requests"])])
    argv.extend(worker["extra_args"])
    argv.extend(["--host", serving["host"], "--port", str(worker["port"])])
    return argv


def _worker_env(profile: dict[str, Any], worker: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    for key, template in profile["serving"]["environment"].items():
        env[key] = template.replace("{gpus}", ",".join(str(gpu) for gpu in worker["gpus"])).replace(
            "{id}", worker["id"]
        )
    return env


def _router_argv(
    profile: dict[str, Any], workers: list[dict[str, Any]], port: int | None = None
) -> list[str]:
    router = profile["router"]
    argv = list(router["executable"])
    if router["disaggregation"]:
        argv.append("--pd-disaggregation")
    for worker in [item for item in workers if item["mode"] == "prefill"]:
        argv.extend(
            [
                "--prefill",
                f"http://<node-{worker['node']}-address>:{worker['port']}",
                str(worker["bootstrap_port"]),
            ]
        )
    for worker in [item for item in workers if item["mode"] == "decode"]:
        argv.extend(["--decode", f"http://<node-{worker['node']}-address>:{worker['port']}"])
    argv.extend(["--host", router["host"], "--port", str(router["port"] if port is None else port)])
    return argv


def _benchmark_argv(profile: dict[str, Any]) -> list[str]:
    benchmark = profile["benchmark"]
    goodput = benchmark["goodput"]
    argv = [
        "aiperf",
        "profile",
        "--url",
        benchmark["url"],
        "--endpoint-type",
        benchmark["endpoint_type"],
        "--endpoint",
        benchmark["endpoint"],
        "--model",
        benchmark["model"],
        "--tokenizer",
        benchmark["tokenizer"],
    ]
    if benchmark["streaming"]:
        argv.append("--streaming")
    argv.extend(
        [
            "-H",
            f"Accept: {benchmark['header_accept']}",
            "--concurrency",
            str(benchmark["concurrency"]),
            "--workers-max",
            str(benchmark["workers_max"]),
            "--api-key",
            benchmark["api_key"],
            "--warmup-duration",
            str(benchmark["warmup_duration_seconds"]),
            "--benchmark-duration",
            str(benchmark["benchmark_duration_seconds"]),
            "--benchmark-grace-period",
            str(benchmark["benchmark_grace_period_seconds"]),
            "--synthetic-input-tokens-mean",
            str(benchmark["synthetic_input_tokens_mean"]),
            "--synthetic-input-tokens-stddev",
            str(benchmark["synthetic_input_tokens_stddev"]),
            "--output-tokens-mean",
            str(benchmark["output_tokens_mean"]),
            "--output-tokens-stddev",
            str(benchmark["output_tokens_stddev"]),
        ]
    )
    for item in benchmark["extra_inputs"]:
        argv.extend(["--extra-inputs", item])
    argv.extend(
        [
            "--num-dataset-entries",
            str(benchmark["num_dataset_entries"]),
            "--random-seed",
            str(benchmark["random_seed"]),
            "--cache-bust",
            benchmark["cache_bust"],
            "--goodput",
            f"time_to_first_token:{goodput['time_to_first_token_ms']} inter_token_latency:{goodput['inter_token_latency_ms']}",
            "--ui",
            benchmark["ui"],
        ]
    )
    return argv


def _ai_phases(profile: dict[str, Any]) -> list[dict[str, Any]]:
    lifecycle = profile["lifecycle"]
    serving = profile["serving"]
    router = profile["router"]
    workers = profile["workers"]
    phases: list[dict[str, Any]] = []

    phases.append(
        {
            "id": "prewarm_model_files",
            "type": "action",
            "depends_on": [],
            "performed": False,
            "description": "read the model weight files once per node before starting workers",
        }
    )
    worker_commands = []
    for worker in workers:
        worker_commands.append(
            {
                "worker": worker["id"],
                "mode": worker["mode"],
                "node": worker["node"],
                "gpus": list(worker["gpus"]),
                "container": dict(serving["container"]),
                "env": _worker_env(profile, worker),
                "argv": _worker_argv(profile, worker),
            }
        )
    phases.append(
        {
            "id": "launch_workers",
            "type": "action",
            "depends_on": ["prewarm_model_files"],
            "performed": False,
            "description": "start every prefill and decode worker on its allocated node and GPU set",
            "commands": worker_commands,
        }
    )
    phases.append(
        {
            "id": "worker_health",
            "type": "gate",
            "depends_on": ["launch_workers"],
            "performed": False,
            "description": "wait for each worker health endpoint",
            "endpoints": [
                f"http://<node-{worker['node']}-address>:{worker['port']}/health" for worker in workers
            ],
        }
    )
    router_depends = ["worker_health"]
    if lifecycle["pair_warmup"]:
        prefill_workers = [worker for worker in workers if worker["mode"] == "prefill"]
        decode_workers = [worker for worker in workers if worker["mode"] == "decode"]
        first_decode = decode_workers[0]
        for index, prefill in enumerate(prefill_workers):
            phase_id = f"pair_warmup_{index}"
            phases.append(
                {
                    "id": phase_id,
                    "type": "action",
                    "depends_on": ["worker_health"],
                    "performed": False,
                    "description": "exercise one prefill-decode pair through a temporary gateway and confirm both worker request counters advance",
                    "command": {
                        "node": router["node"],
                        "container": dict(router["container"]),
                        "argv": _router_argv(
                            profile, [prefill, first_decode], port=router["port"] + 1 + index
                        ),
                    },
                    "warmup": {
                        "readiness_timeout_seconds": 60,
                        "expected_workers": 2,
                        "requests": 8,
                        "request_concurrency": 8,
                    },
                }
            )
            router_depends.append(phase_id)
    phases.append(
        {
            "id": "launch_router",
            "type": "action",
            "depends_on": router_depends,
            "performed": False,
            "description": "start the production prefill-decode router",
            "command": {
                "node": router["node"],
                "container": dict(router["container"]),
                "argv": _router_argv(profile, workers),
            },
        }
    )
    phases.append(
        {
            "id": "router_health",
            "type": "gate",
            "depends_on": ["launch_router"],
            "performed": False,
            "description": "wait for the production router health endpoint",
            "endpoints": [f"http://<node-{router['node']}-address>:{router['port']}/health"],
        }
    )
    benchmark_depends = ["router_health"]
    if lifecycle["production_gateway_warmup"]:
        phases.append(
            {
                "id": "production_gateway_warmup",
                "type": "action",
                "depends_on": ["router_health"],
                "performed": False,
                "description": "send finite nonofficial prompts through the production gateway before the official client",
                "warmup": {
                    "readiness_timeout_seconds": 60,
                    "expected_workers": len(workers),
                    "requests": 8,
                    "request_concurrency": 8,
                },
            }
        )
        benchmark_depends = ["production_gateway_warmup"]
    phases.append(
        {
            "id": "official_benchmark",
            "type": "action",
            "depends_on": benchmark_depends,
            "performed": False,
            "description": "run the unmodified official AIPerf command through the gateway",
            "command": {
                "container": dict(profile["benchmark"]["container"]),
                "argv": _benchmark_argv(profile),
            },
        }
    )
    release_desc = (
        "stop each launched service through its recorded ownership identity; no process-matching command is emitted"
        if lifecycle["managed_launch"]
        else "stop launched worker and router processes; no process-matching command is emitted"
    )
    phases.append(
        {
            "id": "release_processes",
            "type": "action",
            "depends_on": ["official_benchmark"],
            "performed": False,
            "description": release_desc,
        }
    )
    if lifecycle["artifact_acceptance"]:
        phases.append(
            {
                "id": "accept_artifacts",
                "type": "gate",
                "depends_on": ["release_processes"],
                "performed": False,
                "description": "verify export presence, request counts, good request fraction, pair coverage and cleanup completion before releasing dependents",
            }
        )
    for order, phase in enumerate(phases, start=1):
        phase["order"] = order
    return phases


def _stage_argv(profile: dict[str, Any], stage: dict[str, Any]) -> list[str]:
    argv = list(stage["argv"])
    if stage["id"] == "solver" and profile.get("solver_extra_args"):
        argv.extend(profile["solver_extra_args"])
    if not stage["parallel"]:
        return argv
    mpi = profile["runtime"]["mpi"]
    prefix = [mpi["launcher"], "-np", str(mpi["np"])]
    override = mpi.get("host_override")
    if override is not None:
        prefix.extend(
            [
                "--host",
                ",".join(
                    f"<host-{index}>:{override['slots_per_host']}" for index in range(override["hosts"])
                ),
            ]
        )
    prefix.extend(mpi["flags"])
    return prefix + argv


def _hpc_phases(profile: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    delta = profile.get("dictionary_delta")
    prior = profile["preparation_scope"] == "prior_job"
    prerequisites = [dict(item) for item in profile["prerequisites"]]
    preparation_commands: list[dict[str, Any]] = []
    phases: list[dict[str, Any]] = []
    previous = "prepared_case" if prior else None
    for stage in profile["stages"]:
        stage_id = stage["id"]
        if stage["scope"] == "preparation" and prior:
            preparation_commands.append({"argv": list(stage["argv"]), "parallel": False})
            continue
        phase: dict[str, Any] = {
            "id": stage_id,
            "type": "action",
            "depends_on": [previous] if previous else [],
            "performed": False,
            "description": f"run {stage['argv'][0]}",
            "command": {"parallel": stage["parallel"], "argv": _stage_argv(profile, stage)},
        }
        if stage["scope"] == "prelude":
            phase["description"] = "run the MPI transport probe before staging the OpenFOAM case"
        if stage_id == "solver":
            phase["description"] = (
                "run simpleFoam and read the printed Average wall-clock time per time step"
            )
        if delta is not None and stage_id in delta["unchanged_during"]:
            phase["dictionary_check"] = "system/fvSolution equals the preparation snapshot"
        if stage_id == "solver" and delta is not None:
            delta_phase = {
                "id": "apply_solver_delta",
                "type": "action",
                "depends_on": [previous] if previous else [],
                "performed": False,
                "description": "insert the permitted solvers.p entries into the effective system/fvSolution before the solver stage",
                "dictionary_operation": delta,
            }
            phases.append(delta_phase)
            phase["depends_on"] = ["apply_solver_delta"]
        phases.append(phase)
        previous = stage_id
    if prior:
        existing = next((item for item in prerequisites if item["id"] == "prepared_case"), None)
        if existing is None:
            existing = {
                "id": "prepared_case",
                "requirement": "initial case dictionaries are configured and decomposePar -constant followed by restore0Dir -processor completed in a prior preparation job; the case has no postProcessing or PARALLEL.STARTED marker",
            }
            prerequisites.append(existing)
        existing["prerequisite_commands"] = preparation_commands
    for order, phase in enumerate(phases, start=1):
        phase["order"] = order
    return phases, prerequisites


def _summary(profile: dict[str, Any]) -> dict[str, Any]:
    if profile["kind"] == "inference_deployment":
        serving = profile["serving"]
        benchmark = profile["benchmark"]
        workers = profile["workers"]
        resources = profile["resources"]
        prefill = [worker for worker in workers if worker["mode"] == "prefill"]
        decode = [worker for worker in workers if worker["mode"] == "decode"]
        prefill_gpus = sum(len(worker["gpus"]) for worker in prefill)
        decode_gpus = sum(len(worker["gpus"]) for worker in decode)
        total_gpus = prefill_gpus + decode_gpus
        capacity = sum(
            worker["max_running_requests"]
            for worker in decode
            if worker["max_running_requests"] is not None
        )
        phases = _ai_phases(profile)
        return {
            "resources": dict(resources),
            "serving": {
                "model_path": serving["model_path"],
                "served_model_name": serving["served_model_name"],
                "context_length": serving["context_length"],
                "mem_fraction_static": serving["mem_fraction_static"],
                "transfer_backend": serving["disaggregation_transfer_backend"],
                "weight_precision": serving["weight_precision"],
                "kv_cache_precision": serving["kv_cache_precision"],
                "worker_container": dict(serving["container"]),
                "router_container": dict(profile["router"]["container"]),
            },
            "topology": {
                "worker_count": len(workers),
                "prefill_worker_count": len(prefill),
                "decode_worker_count": len(decode),
                "prefill_gpu_count": prefill_gpus,
                "decode_gpu_count": decode_gpus,
                "total_gpus": total_gpus,
                "prefill_gpu_fraction": prefill_gpus / total_gpus if total_gpus else None,
                "prefill_tensor_parallel_sizes": sorted(
                    {worker["tensor_parallel"] for worker in prefill}
                ),
                "decode_tensor_parallel_sizes": sorted({worker["tensor_parallel"] for worker in decode}),
                "decode_expert_parallel_sizes": sorted({worker["expert_parallel"] for worker in decode}),
                "decode_max_running_requests": sorted(
                    {worker["max_running_requests"] for worker in decode}
                ),
                "sum_of_configured_decode_caps": capacity,
            },
            "prefill_effective": dict(serving["prefill_effective"]),
            "benchmark": {
                "concurrency": benchmark["concurrency"],
                "workers_max": benchmark["workers_max"],
                "warmup_duration_seconds": benchmark["warmup_duration_seconds"],
                "benchmark_duration_seconds": benchmark["benchmark_duration_seconds"],
                "benchmark_grace_period_seconds": benchmark["benchmark_grace_period_seconds"],
                "synthetic_input_tokens_mean": benchmark["synthetic_input_tokens_mean"],
                "synthetic_input_tokens_stddev": benchmark["synthetic_input_tokens_stddev"],
                "output_tokens_mean": benchmark["output_tokens_mean"],
                "output_tokens_stddev": benchmark["output_tokens_stddev"],
                "num_dataset_entries": benchmark["num_dataset_entries"],
                "random_seed": benchmark["random_seed"],
                "cache_bust": benchmark["cache_bust"],
                "goodput": dict(benchmark["goodput"]),
                "min_good_request_fraction": benchmark["min_good_request_fraction"],
                "closed_loop": benchmark["closed_loop"],
                "extra_inputs": list(benchmark["extra_inputs"]),
            },
            "lifecycle": {
                "managed_launch": profile["lifecycle"]["managed_launch"],
                "pair_warmup": profile["lifecycle"]["pair_warmup"],
                "production_gateway_warmup": profile["lifecycle"]["production_gateway_warmup"],
                "artifact_acceptance": profile["lifecycle"]["artifact_acceptance"],
                "phase_ids": [phase["id"] for phase in phases],
            },
        }
    resources = profile["resources"]
    alloc = resources["allocation"]
    runtime = profile["runtime"]
    mpi = runtime["mpi"]
    phases, prerequisites = _hpc_phases(profile)
    delta = profile.get("dictionary_delta")
    return {
        "allocation": {
            "nodes": alloc["nodes"],
            "cpus_per_node": alloc["cpus_per_node"],
            "memory_gb_per_node": alloc["memory_gb_per_node"],
            "walltime_seconds": alloc["walltime_seconds"],
            "placement": alloc["placement"],
            "shared_allocation": alloc["shared_allocation"],
        },
        "work": {
            "nodes": resources["work_nodes"],
            "ranks_per_node": resources["ranks_per_node"],
            "ranks": resources["ranks"],
            "cpus_per_node": resources["cpus_per_node"],
            "steps": resources["steps"],
            "rank_steps": resources["ranks"] * resources["steps"],
        },
        "runtime": {
            "variant": profile["variant"],
            "openfoam": runtime["openfoam"],
            "precision": runtime["precision"],
            "threads_per_rank": runtime["threads_per_rank"],
            "mpi_launcher": mpi["launcher"],
            "mpi_np": mpi["np"],
            "mpi_flags": list(mpi["flags"]),
            "host_override": None if mpi.get("host_override") is None else dict(mpi["host_override"]),
            "environment": dict(mpi["environment"]),
            "unset": list(mpi["unset"]),
        },
        "case": {
            "preparation_scope": profile["preparation_scope"],
            "decomposition_method": profile["decomposition"]["method"],
            "decomposition_order": profile["decomposition"]["order"],
            "n_hierarchical": list(profile["decomposition"]["n_hierarchical"]),
            "edits": [dict(edit) for edit in profile["case_setup"]["edits"]],
            "copies": [dict(copy) for copy in profile["case_setup"]["copies"]],
            "dictionary_delta_settings": list(delta["settings"]) if delta is not None else [],
            "solver_extra_args": list(profile.get("solver_extra_args", [])),
            "stage_ids": [stage["id"] for stage in profile["stages"]],
        },
        "planning": {
            "phase_ids": [phase["id"] for phase in phases],
            "prerequisite_ids": [item["id"] for item in prerequisites],
        },
    }


def _metrics(
    profile: dict[str, Any], phases: list[dict[str, Any]], prerequisites: list[dict[str, Any]]
) -> dict[str, Any]:
    summary = _summary(profile)
    if profile["kind"] == "inference_deployment":
        resources = profile["resources"]
        topology = summary["topology"]
        benchmark = summary["benchmark"]
        workers = profile["workers"]
        gpu_slots = resources["nodes"] * resources["gpus_per_node"]
        assigned = sum(len(worker["gpus"]) for worker in workers)
        decode_count = topology["decode_worker_count"]
        decode_gpus = topology["decode_gpu_count"]
        total_gpus = topology["total_gpus"]
        return {
            "gpu_slots": gpu_slots,
            "assigned_gpus": assigned,
            "gpu_coverage_fraction": assigned / gpu_slots if gpu_slots else None,
            "worker_count": topology["worker_count"],
            "prefill_worker_count": topology["prefill_worker_count"],
            "decode_worker_count": decode_count,
            "prefill_gpu_count": topology["prefill_gpu_count"],
            "decode_gpu_count": decode_gpus,
            "prefill_gpu_fraction": topology["prefill_gpu_fraction"],
            "concurrency_per_decode_worker": benchmark["concurrency"] / decode_count
            if decode_count
            else None,
            "concurrency_per_gpu": benchmark["concurrency"] / total_gpus if total_gpus else None,
            "sum_of_configured_decode_caps": topology["sum_of_configured_decode_caps"],
            "prefill_chunked_prefill_size": summary["prefill_effective"]["chunked_prefill_size"],
            "prefill_max_prefill_tokens": summary["prefill_effective"]["max_prefill_tokens"],
            "benchmark_nominal_seconds": (
                benchmark["warmup_duration_seconds"]
                + benchmark["benchmark_duration_seconds"]
                + benchmark["benchmark_grace_period_seconds"]
            ),
            "phase_count": len(phases),
            "prerequisite_count": len(prerequisites),
        }
    resources = profile["resources"]
    alloc = resources["allocation"]
    work = summary["work"]
    return {
        "work_nodes": resources["work_nodes"],
        "ranks_per_node": resources["ranks_per_node"],
        "ranks": resources["ranks"],
        "cpus_per_node": resources["cpus_per_node"],
        "steps": resources["steps"],
        "rank_steps": work["rank_steps"],
        "ranks_per_core_fraction": resources["ranks_per_node"] / resources["cpus_per_node"],
        "allocation_nodes": alloc["nodes"],
        "shared_allocation": alloc["shared_allocation"],
        "allocation_walltime_seconds": alloc["walltime_seconds"],
        "dictionary_delta_entries": len(summary["case"]["dictionary_delta_settings"]),
        "stage_count": len(profile["stages"]),
        "phase_count": len(phases),
        "prerequisite_count": len(prerequisites),
    }


def _resource_request(profile: dict[str, Any]) -> dict[str, Any]:
    if profile["kind"] == "inference_deployment":
        return dict(profile["resources"])
    resources = profile["resources"]
    alloc = resources["allocation"]
    return {
        "allocation_nodes": alloc["nodes"],
        "work_nodes": resources["work_nodes"],
        "ranks_per_node": resources["ranks_per_node"],
        "ranks": resources["ranks"],
        "cpus_per_node": resources["cpus_per_node"],
        "memory_gb_per_node": alloc["memory_gb_per_node"],
        "walltime_seconds": alloc["walltime_seconds"],
        "placement": alloc["placement"],
        "shared_allocation": alloc["shared_allocation"],
    }


def _symbolic_tokens(profile: dict[str, Any]) -> dict[str, str]:
    if profile["kind"] == "inference_deployment":
        tokens = {
            "@model_directory": "caller-supplied directory containing the model config.json and weight files",
            "@transport_devices": "caller-supplied comma-separated UCX device list for the allocated nodes",
        }
        nodes = {worker["node"] for worker in profile["workers"]} | {profile["router"]["node"]}
        for node in sorted(nodes):
            tokens[f"<node-{node}-address>"] = f"routable address of allocated node {node}"
        return tokens
    tokens: dict[str, str] = {}
    override = profile["runtime"]["mpi"].get("host_override")
    if override is not None:
        for index in range(override["hosts"]):
            tokens[f"<host-{index}>"] = f"routable address of allocation host {index} used by this arm"
    return tokens


def plan_profile(profile: dict[str, Any], profiles: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate one profile and return a dry execution plan (never executes)."""
    if (
        profiles is None
        and isinstance(profile, dict)
        and isinstance(profile.get("reference_profile"), str)
    ):
        try:
            profiles = load_profiles(DEFAULT_DATA)
        except (OSError, ValueError, json.JSONDecodeError):
            profiles = None
    errors = validate_profile(profile, known_profiles=profiles)
    if errors:
        raise ProfileError(str(profile.get("name", "<unnamed>")), errors)
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "dry-plan",
        "executed": False,
        "shell_invoked": False,
        "name": profile["name"],
        "title": profile["title"],
        "kind": profile["kind"],
        "platform": profile["platform"],
        "reference_profile": profile.get("reference_profile"),
        "summary": _summary(profile),
        "resource_request": _resource_request(profile),
        "symbolic_tokens": _symbolic_tokens(profile),
    }
    if profile["kind"] == "inference_deployment":
        phases = _ai_phases(profile)
        prerequisites = [dict(item) for item in profile["prerequisites"]]
        plan.update(
            {
                "prerequisites": prerequisites,
                "phases": phases,
                "postconditions": list(profile["postconditions"]),
                "dictionary_delta": None,
                "environment": None,
            }
        )
    else:
        phases, prerequisites = _hpc_phases(profile)
        plan.update(
            {
                "prerequisites": prerequisites,
                "phases": phases,
                "postconditions": list(profile["postconditions"]),
                "dictionary_delta": profile.get("dictionary_delta"),
                "environment": {
                    "set": dict(profile["runtime"]["mpi"]["environment"]),
                    "unset": list(profile["runtime"]["mpi"]["unset"]),
                },
                "case_setup": profile["case_setup"],
            }
        )
    reference = profile.get("reference_profile")
    if reference is not None and profiles is not None and reference in profiles:
        plan["delta_vs_reference"] = config_delta(reference, profile["name"], profiles)
    else:
        plan["delta_vs_reference"] = None
    return plan


def _diff(base: Any, target: Any, path: str, changes: list[dict[str, Any]]) -> None:
    if isinstance(base, dict) and isinstance(target, dict):
        for key in sorted(set(base) | set(target)):
            next_path = f"{path}.{key}" if path else key
            if key not in base:
                changes.append({"path": next_path, "from": None, "to": target[key]})
            elif key not in target:
                changes.append({"path": next_path, "from": base[key], "to": None})
            else:
                _diff(base[key], target[key], next_path, changes)
        return
    if base != target:
        changes.append({"path": path, "from": base, "to": target})


def config_delta(base: Any, target: Any, profiles: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return changed normalized configuration paths between two profiles.

    Each argument may be a loaded profile mapping or a profile name. Names are
    resolved from ``profiles`` or, when omitted, from the packaged data folder.
    """
    mapping = profiles if profiles is not None else load_profiles(DEFAULT_DATA)

    def resolve(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            if value not in mapping:
                raise KeyError(f"unknown profile {value!r}")
            return mapping[value]
        raise TypeError("profile must be a mapping or a profile name")

    base_profile = resolve(base)
    target_profile = resolve(target)
    for candidate in (base_profile, target_profile):
        errors = validate_profile(candidate, known_profiles=mapping)
        if errors:
            raise ProfileError(str(candidate.get("name", "<unnamed>")), errors)
    changes: list[dict[str, Any]] = []
    _diff(_summary(base_profile), _summary(target_profile), "", changes)
    return {
        "base": base_profile["name"],
        "target": target_profile["name"],
        "changed_count": len(changes),
        "changes": changes,
    }


def _validated_pair(
    profiles: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], dict[str, dict[str, Any]]]:
    errors: dict[str, list[str]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for stem, profile in profiles.items():
        errs = validate_profile(profile, known_profiles=profiles)
        errors[stem] = errs
        if errs:
            continue
        if profile["kind"] == "inference_deployment":
            phases, prerequisites = _ai_phases(profile), profile["prerequisites"]
        else:
            phases, prerequisites = _hpc_phases(profile)
        summaries[stem] = _summary(profile)
        metrics[stem] = _metrics(profile, phases, prerequisites)
    return summaries, errors, metrics


def analyze(data: Path) -> dict[str, Any]:
    """Summarize and validate every profile in ``data``; all numbers are finite."""
    directory = Path(data)
    profiles = load_profiles(directory)
    summaries, errors, profile_metrics = _validated_pair(profiles)
    validation_errors = {name: errs for name, errs in errors.items() if errs}
    valid = not validation_errors
    counts = {"inference_deployment": 0, "openfoam_batch": 0}
    for profile in profiles.values():
        kind = profile.get("kind")
        if kind in counts:
            counts[kind] += 1

    metrics_out: dict[str, Any] = {
        "inference": {
            "gpu_slots_by_profile": {},
            "gpu_coverage_fraction_by_profile": {},
            "worker_count_by_profile": {},
            "concurrency_by_profile": {},
            "prefill_gpu_fraction_by_profile": {},
            "sum_of_configured_decode_caps_by_profile": {},
        },
        "openfoam": {
            "work_nodes_counts": {},
            "ranks_per_node_by_profile": {},
            "rank_steps_by_profile": {},
            "dictionary_delta_entries_by_profile": {},
        },
        "deltas": {},
    }
    for name, summary in summaries.items():
        profile = profiles[name]
        values = profile_metrics[name]
        if profile["kind"] == "inference_deployment":
            inference = metrics_out["inference"]
            inference["gpu_slots_by_profile"][name] = values["gpu_slots"]
            inference["gpu_coverage_fraction_by_profile"][name] = values["gpu_coverage_fraction"]
            inference["worker_count_by_profile"][name] = values["worker_count"]
            inference["concurrency_by_profile"][name] = summary["benchmark"]["concurrency"]
            inference["prefill_gpu_fraction_by_profile"][name] = values["prefill_gpu_fraction"]
            inference["sum_of_configured_decode_caps_by_profile"][name] = values[
                "sum_of_configured_decode_caps"
            ]
        else:
            openfoam = metrics_out["openfoam"]
            key = str(values["work_nodes"])
            openfoam["work_nodes_counts"][key] = openfoam["work_nodes_counts"].get(key, 0) + 1
            openfoam["ranks_per_node_by_profile"][name] = values["ranks_per_node"]
            openfoam["rank_steps_by_profile"][name] = values["rank_steps"]
            openfoam["dictionary_delta_entries_by_profile"][name] = values["dictionary_delta_entries"]

    pairs: list[tuple[str, str]] = []
    for name in sorted(profiles):
        reference = profiles[name].get("reference_profile")
        if name in summaries and isinstance(reference, str) and reference in summaries:
            pairs.append((reference, name))
    if "ai-team-managed" in summaries and "ai-team-direct" in summaries:
        pairs.append(("ai-team-direct", "ai-team-managed"))
    seen: set[tuple[str, str]] = set()
    for base, target in pairs:
        if (base, target) in seen:
            continue
        seen.add((base, target))
        delta = config_delta(base, target, profiles)
        metrics_out["deltas"][f"{base}__vs__{target}"] = delta

    profiles_out: dict[str, Any] = {}
    for stem, profile in profiles.items():
        errs = errors[stem]
        profiles_out[stem] = {
            "state": "valid" if not errs else "invalid",
            "kind": profile.get("kind"),
            "title": profile.get("title"),
            "summary": summaries.get(stem, {}),
            "metrics": profile_metrics.get(stem, {}),
            "valid": not errs,
            "errors": errs,
        }
    return {
        "schema": ANALYSIS_SCHEMA,
        "profile_count": len(profiles),
        "counts": counts,
        "validation": {
            "all_valid": valid,
            "error_count": sum(len(errs) for errs in validation_errors.values()),
            "errors": validation_errors,
        },
        "metrics": metrics_out,
        "profiles": profiles_out,
    }


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="analysis.py",
        description="Validate and dry-plan normalized deployment profiles without executing anything.",
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="directory containing profile JSON files"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="list available profiles")
    validate_parser = subparsers.add_parser("validate", help="validate profiles")
    validate_parser.add_argument("names", nargs="*", help="profile names; defaults to all")
    plan_parser = subparsers.add_parser("plan", help="emit a dry plan for one profile")
    plan_parser.add_argument("name")
    delta_parser = subparsers.add_parser("delta", help="emit changed config paths between two profiles")
    delta_parser.add_argument("base")
    delta_parser.add_argument("target")
    subparsers.add_parser("analyze", help="emit profile metrics, validation and deltas")
    args = parser.parse_args(argv)
    try:
        profiles = load_profiles(args.data)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        _emit({"valid": False, "error": str(error)})
        return 1
    if args.command == "list":
        _emit(
            {
                "profile_count": len(profiles),
                "profiles": [
                    {"name": stem, "title": profile.get("title"), "kind": profile.get("kind")}
                    for stem, profile in profiles.items()
                ],
            }
        )
        return 0
    if args.command == "validate":
        names = args.names or sorted(profiles)
        errors: dict[str, list[str]] = {}
        missing = [name for name in names if name not in profiles]
        for name in missing:
            errors[name] = ["profile not found"]
        for name in names:
            if name in profiles:
                found = validate_profile(profiles[name], known_profiles=profiles)
                if found:
                    errors[name] = found
        all_valid = not errors
        _emit({"valid": all_valid, "profile_count": len(names), "errors": errors})
        return 0 if all_valid else 1
    if args.command == "plan":
        if args.name not in profiles:
            _emit({"valid": False, "name": args.name, "errors": ["profile not found"]})
            return 1
        try:
            plan = plan_profile(profiles[args.name], profiles)
        except ProfileError as error:
            _emit({"valid": False, "name": error.name, "errors": error.errors})
            return 1
        _emit(plan)
        return 0
    if args.command == "delta":
        errors: dict[str, list[str]] = {}
        for name in (args.base, args.target):
            if name not in profiles:
                errors[name] = ["profile not found"]
            else:
                found = validate_profile(profiles[name], known_profiles=profiles)
                if found:
                    errors[name] = found
        if errors:
            _emit({"valid": False, "errors": errors})
            return 1
        _emit(config_delta(args.base, args.target, profiles))
        return 0
    result = analyze(args.data)
    _emit(result)
    return 0 if result["validation"]["all_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
