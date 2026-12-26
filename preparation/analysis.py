"""Standalone analysis for the July H100 MIG benchmark datasets."""

from __future__ import annotations

import gzip
import json
import math
import pathlib
import statistics

CLOSED_LOOP_CONCURRENCIES = (1, 4, 8, 16, 24, 32, 64)
OFFERED_RATES = (2.0, 2.5, 3.0)
PREFIX_VARIANTS = ("exact_prefix", "early_miss", "random_custom")
RESERVED_TOKEN_SETTINGS = (512, 192)
HYBRID_LENGTHS = (128, 512, 1500, 4000, 8000)
HYBRID_SAMPLES_PER_LENGTH = 3
QUEUE_METRIC = "decode_prealloc_queue_requests"

BASE_METRICS = (
    "request_throughput_per_s",
    "output_throughput_tok_per_s",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "e2e_proxy_p50_ms",
    "e2e_proxy_p95_ms",
    "e2e_proxy_p99_ms",
    "queue_peak_requests",
)
SUMMARY_METRICS = BASE_METRICS
RESERVATION_METRICS = tuple(name for name in BASE_METRICS if name != "e2e_proxy_p95_ms")
PREFIX_METRICS = SUMMARY_METRICS + (
    "cached_token_delta_median",
    "cached_token_engine_spread",
    "prefill_cache_hit_rate_max",
    "decode_cache_hit_rate_max",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value, where: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{where}: expected a number",
    )
    result = float(value)
    _require(math.isfinite(result), f"{where}: non-finite number")
    return result


def _nonnegative(value, where: str) -> float:
    result = _number(value, where)
    _require(result >= 0.0, f"{where}: negative number")
    return result


def _positive(value, where: str) -> float:
    result = _number(value, where)
    _require(result > 0.0, f"{where}: must be positive")
    return result


def _integer(value, where: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), f"{where}: expected an integer")
    return value


def _string(value, where: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{where}: expected a non-empty string")
    return value


def _int_list(value, where: str) -> list[int]:
    _require(isinstance(value, list), f"{where}: expected a list")
    return [_integer(item, f"{where}[{index}]") for index, item in enumerate(value)]


def _sentinel_or_number(value, where: str):
    if value == "Infinity":
        return None
    if isinstance(value, float):
        if math.isnan(value) or value < 0.0:
            raise ValueError(f"{where}: invalid non-finite request rate")
        if value == math.inf:
            return None
    if isinstance(value, bool):
        raise ValueError(f"{where}: invalid request rate")
    if isinstance(value, (int, float)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{where}: non-finite request rate")
        return result
    raise ValueError(f"{where}: invalid request rate")


def _percentile(values: list[float], q: float) -> float:
    _require(bool(values), "percentile requires non-empty values")
    ordered = values  # series is ordered once for all requested quantiles
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def _metric_summary(points: list[float], where: str) -> dict:
    _require(bool(points), f"{where}: no points to summarize")
    values = [_number(value, where) for value in points]
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "points": values,
    }


def _timing_arrays(entry: dict, completed: int, output_len: int, where: str):
    _require(isinstance(entry, dict), f"{where}: timing arrays must be an object")
    ttft_raw = entry.get("ttft_seconds")
    itl_raw = entry.get("itl_seconds")
    _require(isinstance(ttft_raw, list), f"{where}: ttft_seconds must be a list")
    _require(isinstance(itl_raw, list), f"{where}: itl_seconds must be a list")
    _require(len(ttft_raw) == completed, f"{where}: ttft_seconds length mismatch")
    _require(len(itl_raw) == completed, f"{where}: itl_seconds length mismatch")
    ttft_ms: list[float] = []
    itl_ms_rows: list[list[float]] = []
    itl_flat: list[float] = []
    for index in range(completed):
        ttft = _nonnegative(ttft_raw[index], f"{where}.ttft_seconds[{index}]") * 1000.0
        _require(math.isfinite(ttft), f"{where}: non-finite TTFT ms")
        ttft_ms.append(ttft)
        row = itl_raw[index]
        _require(isinstance(row, list), f"{where}.itl_seconds[{index}]: expected a list")
        _require(len(row) == output_len - 1, f"{where}.itl_seconds[{index}]: incomplete sample")
        if not all(type(v) in (float, int) and v >= 0 and math.isfinite(v * 1000) for v in row):
            raise ValueError(f"{where}.itl_seconds[{index}]: negative or non-finite number")
        itl_ms_rows.append([v * 1000 for v in row])
        itl_flat.extend(itl_ms_rows[-1])
    return ttft_ms, itl_ms_rows, itl_flat


def _base_metrics(
    ttft_ms: list[float],
    itl_rows: list[list[float]],
    itl_flat: list[float],
    duration_s: float,
    total_output_tokens: int,
    queue_peak: float | None,
    where: str,
) -> dict:
    completed = len(ttft_ms)
    _require(len(itl_rows) == completed, f"{where}: ITL row count mismatch")
    _require(duration_s > 0.0, f"{where}: duration must be positive")
    e2e_proxy = [ttft_ms[index] + sum(itl_rows[index]) for index in range(completed)]
    metrics = {
        "request_throughput_per_s": completed / duration_s,
        "output_throughput_tok_per_s": total_output_tokens / duration_s,
        "itl_interval_count": len(itl_flat),
    }
    if queue_peak is not None:
        metrics["queue_peak_requests"] = queue_peak
    for prefix, series in [("ttft", ttft_ms), ("itl", itl_flat), ("e2e_proxy", e2e_proxy)]:
        ordered = sorted(series)
        for pct in (50, 95, 99):
            metrics[f"{prefix}_p{pct}_ms"] = _percentile(ordered, pct / 100)
    for key, value in metrics.items():
        _number(value, f"{where}.{key}")
    return metrics


def _queue_stats(queue_series, where: str):
    _require(isinstance(queue_series, list) and bool(queue_series), f"{where}: queue series missing")
    peaks_by_engine: dict[str, float] = {}
    sample_counts: dict[str, int] = {}
    for series in queue_series:
        _require(isinstance(series, dict), f"{where}: malformed queue series")
        engine = _string(series.get("engine"), f"{where}.queue.engine")
        _require(engine not in peaks_by_engine, f"{where}: duplicate queue engine")
        times = series.get("time_s")
        values = series.get("values")
        _require(isinstance(times, list) and bool(times), f"{where}: queue times missing or empty")
        _require(isinstance(values, list) and bool(values), f"{where}: queue values missing or empty")
        _require(len(times) == len(values), f"{where}: queue time/value length mismatch")
        parsed_times = []
        for value in times:
            parsed_times.append(_number(value, f"{where}.queue.time"))
        _require(
            all(parsed_times[index] >= parsed_times[index - 1] for index in range(1, len(parsed_times))),
            f"{where}: queue timestamps not monotonic",
        )
        parsed_values = [_nonnegative(value, f"{where}.queue.value") for value in values]
        peaks_by_engine[engine] = max(parsed_values)
        sample_counts[engine] = len(parsed_values)
    _require("decode" in peaks_by_engine, f"{where}: decode queue series missing")
    return peaks_by_engine["decode"], peaks_by_engine, sample_counts, sample_counts["decode"]


def _validate_workload_run(workload: dict, where: str, *, constant_input: bool):
    _require(isinstance(workload, dict), f"{where}: workload must be an object")
    mode = workload.get("mode")
    offered = _sentinel_or_number(workload.get("request_rate"), f"{where}.workload.request_rate")
    if mode == "closed_loop":
        _require(offered is None, f"{where}: closed-loop request_rate must be the Infinity sentinel")
    elif mode == "fixed_qps":
        _require(
            offered is not None and offered > 0.0, f"{where}: fixed_qps requires a finite positive rate"
        )
    else:
        raise ValueError(f"{where}: unsupported workload mode")
    requested = _integer(workload.get("requested_requests"), f"{where}.requested_requests")
    completed = _integer(workload.get("completed_requests"), f"{where}.completed_requests")
    _require(requested > 0 and completed == requested, f"{where}: incomplete workload samples")
    warmup = _integer(workload.get("warmup_requests"), f"{where}.warmup_requests")
    seed = _integer(workload.get("seed"), f"{where}.seed")
    output_len = _integer(workload.get("output_len"), f"{where}.output_len")
    _require(output_len > 1, f"{where}: output_len must exceed one token")
    concurrency = _integer(workload.get("concurrency"), f"{where}.concurrency")
    _require(concurrency > 0, f"{where}: concurrency must be positive")
    duration_s = _positive(workload.get("duration_s"), f"{where}.duration_s")
    total_input = _integer(workload.get("total_input_tokens"), f"{where}.total_input_tokens")
    total_output = _integer(workload.get("total_output_tokens"), f"{where}.total_output_tokens")
    input_lens = _int_list(workload.get("input_lens"), f"{where}.input_lens")
    output_lens = _int_list(workload.get("output_lens"), f"{where}.output_lens")
    _require(
        len(input_lens) == completed and len(output_lens) == completed,
        f"{where}: length array count mismatch",
    )
    _require(all(value > 0 for value in input_lens), f"{where}: input lengths must be positive")
    _require(all(value > 0 for value in output_lens), f"{where}: output lengths must be positive")
    _require(sum(input_lens) == total_input, f"{where}: total_input_tokens mismatch")
    _require(sum(output_lens) == total_output, f"{where}: total_output_tokens mismatch")
    _require(set(output_lens) == {output_len}, f"{where}: output lengths do not match output_len")
    if constant_input:
        input_len = _integer(workload.get("input_len"), f"{where}.input_len")
        _require(input_len > 0, f"{where}: input_len must be positive")
        _require(set(input_lens) == {input_len}, f"{where}: input lengths do not match input_len")
    else:
        input_len = None
    _require(
        _integer(workload.get("errors_nonempty_count"), f"{where}.errors_nonempty_count") == 0,
        f"{where}: non-empty errors present",
    )
    _require(workload.get("process_generation_stable") is True, f"{where}: process generation unstable")
    workload_sha = _string(workload.get("workload_sha256"), f"{where}.workload_sha256")
    return {
        "mode": mode,
        "offered_request_rate_per_s": offered,
        "requested_requests": requested,
        "completed_requests": completed,
        "warmup_requests": warmup,
        "seed": seed,
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "duration_s": duration_s,
        "total_output_tokens": total_output,
        "input_lens": input_lens,
        "output_lens": output_lens,
        "workload_sha256": workload_sha,
        "process_generation_stable": True,
    }


def _prefix_cache_metrics(prefix_cache: dict, where: str):
    _require(isinstance(prefix_cache, dict), f"{where}: prefix_cache must be an object")
    before = prefix_cache.get("cached_tokens_before")
    after = prefix_cache.get("cached_tokens_after")
    hit = prefix_cache.get("cache_hit_rate_series")
    _require(
        isinstance(before, dict) and isinstance(after, dict), f"{where}: cached token snapshots missing"
    )
    _require(
        set(before) == {"prefill", "decode"} and set(after) == {"prefill", "decode"},
        f"{where}: cached token snapshots must contain both engines",
    )
    b_pre = _nonnegative(before["prefill"], f"{where}.before.prefill")
    b_dec = _nonnegative(before["decode"], f"{where}.before.decode")
    a_pre = _nonnegative(after["prefill"], f"{where}.after.prefill")
    a_dec = _nonnegative(after["decode"], f"{where}.after.decode")
    d_pre = a_pre - b_pre
    d_dec = a_dec - b_dec
    _require(d_pre >= 0.0 and d_dec >= 0.0, f"{where}: cached token counter decreased")
    _require(
        isinstance(hit, dict) and set(hit) == {"prefill", "decode"},
        f"{where}: cache hit rate series missing an engine",
    )
    hit_max = {}
    for engine in ("prefill", "decode"):
        values = hit[engine]
        _require(
            isinstance(values, list) and bool(values), f"{where}.{engine}: cache hit rate series empty"
        )
        parsed = []
        for value in values:
            rate = _number(value, f"{where}.cache_hit_rate")
            _require(0.0 <= rate <= 1.0, f"{where}: cache hit rate outside [0, 1]")
            parsed.append(rate)
        hit_max[engine] = max(parsed)
    return {
        "cached_tokens_before_prefill": b_pre,
        "cached_tokens_before_decode": b_dec,
        "cached_tokens_after_prefill": a_pre,
        "cached_tokens_after_decode": a_dec,
        "cached_tokens_delta_prefill": d_pre,
        "cached_tokens_delta_decode": d_dec,
        "cached_token_delta_median": statistics.median([d_pre, d_dec]),
        "cached_token_engine_spread": abs(d_pre - d_dec),
        "prefill_cache_hit_rate_max": hit_max["prefill"],
        "decode_cache_hit_rate_max": hit_max["decode"],
    }


def _condition_summary(per_load: list[dict], predicate, conditions, metric_names, where: str) -> dict:
    output = {}
    for condition in conditions:
        selected = [record for record in per_load if predicate(record) == condition]
        selected.sort(key=lambda record: record["repetition"])
        _require(bool(selected), f"{where}: missing condition {condition}")
        entry = {"samples": len(selected)}
        for metric in metric_names:
            entry[metric] = _metric_summary(
                [_number(record.get(metric), f"{where}.{condition}.{metric}") for record in selected],
                f"{where}.{condition}.{metric}",
            )
        output[str(condition)] = entry
    return output


def _analyze_loads(data_dir: pathlib.Path) -> dict:
    payload = json.loads((data_dir / "loads.json").read_text(encoding="utf-8"))
    with gzip.open(data_dir / "loads_arrays.json.gz", "rt", encoding="utf-8") as handle:
        arrays = json.load(handle)
    _require(isinstance(payload, dict) and isinstance(arrays, dict), "loads data malformed")
    closed_loads = payload.get("closed_loop_loads")
    rate_loads = payload.get("offered_rate_loads")
    prefix_loads = payload.get("prefix_loads")
    _require(isinstance(closed_loads, list), "closed_loop_loads missing")
    _require(isinstance(rate_loads, list), "offered_rate_loads missing")
    _require(isinstance(prefix_loads, list), "prefix_loads missing")
    closed_arrays = arrays.get("closed_loop")
    rate_arrays = arrays.get("offered_rate")
    prefix_arrays = arrays.get("prefix")
    for name, value in (
        ("closed_loop", closed_arrays),
        ("offered_rate", rate_arrays),
        ("prefix", prefix_arrays),
    ):
        _require(isinstance(value, dict), f"loads_arrays.{name} missing")

    closed_expected = {(c, r) for c in CLOSED_LOOP_CONCURRENCIES for r in (1, 2)}
    closed_seen = set()
    closed_per_load = []
    _require(len(closed_loads) == 14, "closed-loop load count must be 14")
    for item in closed_loads:
        _require(isinstance(item, dict), "closed-loop load record malformed")
        key = _string(item.get("load_key"), "closed_loop.load_key")
        concurrency = _integer(item.get("concurrency"), f"{key}.concurrency")
        repetition = _integer(item.get("repetition"), f"{key}.repetition")
        _require(
            (concurrency, repetition) in closed_expected, f"{key}: unexpected closed-loop condition"
        )
        _require((concurrency, repetition) not in closed_seen, f"{key}: duplicate closed-loop condition")
        closed_seen.add((concurrency, repetition))
        _require(key in closed_arrays, f"{key}: timing arrays missing")
        workload = _validate_workload_run(item.get("workload"), key, constant_input=True)
        _require(workload["mode"] == "closed_loop", f"{key}: mode mismatch")
        _require(workload["requested_requests"] == 100, f"{key}: expected 100 requests")
        _require(workload["concurrency"] == concurrency, f"{key}: concurrency mismatch")
        queue_peak, _, _, queue_count = _queue_stats(item.get("queue_series"), key)
        ttft_ms, itl_rows, itl_flat = _timing_arrays(
            closed_arrays[key], workload["completed_requests"], workload["output_len"], key
        )
        metrics = _base_metrics(
            ttft_ms,
            itl_rows,
            itl_flat,
            workload["duration_s"],
            workload["total_output_tokens"],
            queue_peak,
            key,
        )
        record = {
            "load_key": key,
            "concurrency": concurrency,
            "repetition": repetition,
            "requested_requests": workload["requested_requests"],
            "completed_requests": workload["completed_requests"],
            **metrics,
            "queue_sample_count": queue_count,
        }
        closed_per_load.append(record)
    _require(closed_seen == closed_expected, "closed-loop loads are incomplete")
    _require(
        set(closed_arrays) == {record["load_key"] for record in closed_per_load},
        "closed-loop timing arrays do not match loads",
    )

    rate_expected = {(rate, rep) for rate in OFFERED_RATES for rep in (1, 2)}
    rate_seen = set()
    rate_per_load = []
    _require(len(rate_loads) == 6, "offered-rate load count must be 6")
    for item in rate_loads:
        _require(isinstance(item, dict), "offered-rate load record malformed")
        key = _string(item.get("load_key"), "offered_rate.load_key")
        offered = _positive(item.get("offered_request_rate_per_s"), f"{key}.offered_request_rate_per_s")
        repetition = _integer(item.get("repetition"), f"{key}.repetition")
        _require((offered, repetition) in rate_expected, f"{key}: unexpected offered-rate condition")
        _require((offered, repetition) not in rate_seen, f"{key}: duplicate offered-rate condition")
        rate_seen.add((offered, repetition))
        _require(key in rate_arrays, f"{key}: timing arrays missing")
        workload = _validate_workload_run(item.get("workload"), key, constant_input=True)
        _require(workload["mode"] == "fixed_qps", f"{key}: mode mismatch")
        _require(workload["offered_request_rate_per_s"] == offered, f"{key}: offered rate mismatch")
        _require(workload["requested_requests"] == 100, f"{key}: expected 100 requests")
        queue_peak, _, _, queue_count = _queue_stats(item.get("queue_series"), key)
        ttft_ms, itl_rows, itl_flat = _timing_arrays(
            rate_arrays[key], workload["completed_requests"], workload["output_len"], key
        )
        metrics = _base_metrics(
            ttft_ms,
            itl_rows,
            itl_flat,
            workload["duration_s"],
            workload["total_output_tokens"],
            queue_peak,
            key,
        )
        rate_per_load.append(
            {
                "load_key": key,
                "offered_request_rate_per_s": offered,
                "repetition": repetition,
                "requested_requests": workload["requested_requests"],
                "completed_requests": workload["completed_requests"],
                **metrics,
                "queue_sample_count": queue_count,
            }
        )
    _require(rate_seen == rate_expected, "offered-rate loads are incomplete")
    _require(
        set(rate_arrays) == {record["load_key"] for record in rate_per_load},
        "offered-rate timing arrays do not match loads",
    )

    prefix_expected = {(variant, rep) for variant in PREFIX_VARIANTS for rep in (1, 2, 3)}
    prefix_seen = set()
    prefix_per_load = []
    _require(len(prefix_loads) == 9, "prefix load count must be 9")
    for item in prefix_loads:
        _require(isinstance(item, dict), "prefix load record malformed")
        key = _string(item.get("load_key"), "prefix.load_key")
        variant = _string(item.get("variant"), f"{key}.variant")
        repetition = _integer(item.get("repetition"), f"{key}.repetition")
        _require((variant, repetition) in prefix_expected, f"{key}: unexpected prefix condition")
        _require((variant, repetition) not in prefix_seen, f"{key}: duplicate prefix condition")
        prefix_seen.add((variant, repetition))
        _require(key in prefix_arrays, f"{key}: timing arrays missing")
        workload = _validate_workload_run(item.get("workload"), key, constant_input=True)
        _require(workload["mode"] == "closed_loop", f"{key}: mode mismatch")
        _require(workload["requested_requests"] == 100, f"{key}: expected 100 requests")
        queue_peak, _, _, queue_count = _queue_stats(item.get("queue_series"), key)
        cache_metrics = _prefix_cache_metrics(item.get("prefix_cache"), key)
        ttft_ms, itl_rows, itl_flat = _timing_arrays(
            prefix_arrays[key], workload["completed_requests"], workload["output_len"], key
        )
        metrics = _base_metrics(
            ttft_ms,
            itl_rows,
            itl_flat,
            workload["duration_s"],
            workload["total_output_tokens"],
            queue_peak,
            key,
        )
        prefix_per_load.append(
            {
                "load_key": key,
                "variant": variant,
                "repetition": repetition,
                "requested_requests": workload["requested_requests"],
                "completed_requests": workload["completed_requests"],
                **metrics,
                "queue_sample_count": queue_count,
                **cache_metrics,
            }
        )
    _require(prefix_seen == prefix_expected, "prefix loads are incomplete")
    _require(
        set(prefix_arrays) == {record["load_key"] for record in prefix_per_load},
        "prefix timing arrays do not match loads",
    )

    by_concurrency = _condition_summary(
        closed_per_load,
        lambda record: record["concurrency"],
        CLOSED_LOOP_CONCURRENCIES,
        SUMMARY_METRICS,
        "closed_loop.by_concurrency",
    )
    by_rate = _condition_summary(
        rate_per_load,
        lambda record: record["offered_request_rate_per_s"],
        OFFERED_RATES,
        SUMMARY_METRICS,
        "offered_rate.by_offered_rate_per_s",
    )
    by_variant = _condition_summary(
        prefix_per_load,
        lambda record: record["variant"],
        PREFIX_VARIANTS,
        PREFIX_METRICS,
        "prefix.by_variant",
    )

    rps_by_concurrency = {
        concurrency: by_concurrency[str(concurrency)]["request_throughput_per_s"]["median"]
        for concurrency in CLOSED_LOOP_CONCURRENCIES
    }
    max_concurrency = max(CLOSED_LOOP_CONCURRENCIES, key=lambda c: rps_by_concurrency[c])
    max_rps = rps_by_concurrency[max_concurrency]
    threshold = 0.95 * max_rps
    meeting = [c for c in CLOSED_LOOP_CONCURRENCIES if rps_by_concurrency[c] >= threshold]
    _require(bool(meeting), "no closed-loop concurrency meets the 95% threshold")
    threshold_concurrency = min(meeting)
    concurrency_16_rps = rps_by_concurrency[16]
    decision_boundary = {
        "max_median_request_throughput_per_s": max_rps,
        "max_median_concurrency": max_concurrency,
        "threshold_fraction": 0.95,
        "threshold_request_throughput_per_s": threshold,
        "threshold_concurrency": threshold_concurrency,
        "threshold_concurrency_median_request_throughput_per_s": rps_by_concurrency[
            threshold_concurrency
        ],
        "concurrency_16_median_request_throughput_per_s": concurrency_16_rps,
        "concurrency_16_fraction_of_max_median": concurrency_16_rps / max_rps,
        "concurrency_16_threshold_gap_per_s": concurrency_16_rps - threshold,
    }
    return {
        "closed_loop": {
            "per_load": closed_per_load,
            "by_concurrency": by_concurrency,
            "decision_boundary": decision_boundary,
        },
        "offered_rate": {
            "per_load": rate_per_load,
            "by_offered_rate_per_s": by_rate,
        },
        "prefix": {
            "per_load": prefix_per_load,
            "by_variant": by_variant,
        },
    }


def _reservation_server(server: dict, reserved: int, where: str) -> dict:
    _require(isinstance(server, dict), f"{where}: server must be an object")
    model_id = _string(server.get("model_id"), f"{where}.server.model_id")
    revision = _string(server.get("model_revision"), f"{where}.server.model_revision")
    max_tokens = _integer(server.get("max_total_num_tokens"), f"{where}.server.max_total_num_tokens")
    _require(max_tokens > 0, f"{where}: max_total_num_tokens must be positive")
    server_reserved = _integer(
        server.get("num_reserved_decode_tokens"), f"{where}.server.num_reserved_decode_tokens"
    )
    _require(server_reserved == reserved, f"{where}: server reservation does not match run")
    mode = _string(server.get("disaggregation_mode"), f"{where}.server.disaggregation_mode")
    backend = _string(server.get("transfer_backend"), f"{where}.server.transfer_backend")
    tp_size = _integer(server.get("tp_size"), f"{where}.server.tp_size")
    _require(tp_size > 0, f"{where}: tp_size must be positive")
    mem_fraction = _number(server.get("mem_fraction_static"), f"{where}.server.mem_fraction_static")
    context_length = _integer(server.get("context_length"), f"{where}.server.context_length")
    _require(context_length > 0, f"{where}: context_length must be positive")
    config_sha = _string(server.get("server_config_sha256"), f"{where}.server.server_config_sha256")
    return {
        "model_id": model_id,
        "model_revision": revision,
        "max_total_num_tokens": max_tokens,
        "num_reserved_decode_tokens": server_reserved,
        "disaggregation_mode": mode,
        "transfer_backend": backend,
        "tp_size": tp_size,
        "mem_fraction_static": mem_fraction,
        "context_length": context_length,
        "server_config_sha256": config_sha,
    }


def _hybrid_server(server: dict, topology: str, where: str) -> dict:
    _require(isinstance(server, dict), f"{where}: server must be an object")
    model_id = _string(server.get("model_id"), f"{where}.server.model_id")
    revision = _string(server.get("model_revision"), f"{where}.server.model_revision")
    max_tokens = _integer(server.get("max_total_num_tokens"), f"{where}.server.max_total_num_tokens")
    _require(max_tokens > 0, f"{where}: max_total_num_tokens must be positive")
    reserved = _integer(
        server.get("num_reserved_decode_tokens"), f"{where}.server.num_reserved_decode_tokens"
    )
    mode = _string(server.get("disaggregation_mode"), f"{where}.server.disaggregation_mode")
    expected_mode = "collocated" if topology == "collocated" else "disaggregated"
    _require(mode == expected_mode, f"{where}: server mode does not match topology")
    tp_size = _integer(server.get("tp_size"), f"{where}.server.tp_size")
    _require(tp_size > 0, f"{where}: tp_size must be positive")
    mem_fraction = _number(server.get("mem_fraction_static"), f"{where}.server.mem_fraction_static")
    context_length = _integer(server.get("context_length"), f"{where}.server.context_length")
    _require(context_length > 0, f"{where}: context_length must be positive")
    config_sha = _string(server.get("server_config_sha256"), f"{where}.server.server_config_sha256")
    return {
        "model_id": model_id,
        "model_revision": revision,
        "max_total_num_tokens": max_tokens,
        "num_reserved_decode_tokens": reserved,
        "disaggregation_mode": mode,
        "tp_size": tp_size,
        "mem_fraction_static": mem_fraction,
        "context_length": context_length,
        "server_config_sha256": config_sha,
    }


def _analyze_reservation(data_dir: pathlib.Path) -> dict:
    payload = json.loads((data_dir / "reservation.json").read_text(encoding="utf-8"))
    with gzip.open(data_dir / "reservation_arrays.json.gz", "rt", encoding="utf-8") as handle:
        arrays = json.load(handle)
    _require(isinstance(payload, dict) and isinstance(arrays, dict), "reservation data malformed")
    runs = payload.get("runs")
    pair_entries = payload.get("pairs")
    _require(isinstance(runs, list) and isinstance(pair_entries, list), "reservation runs/pairs missing")
    _require(len(runs) == 6, "reservation must contain six valid runs")
    keys = []
    for run in runs:
        _require(isinstance(run, dict), "reservation run malformed")
        keys.append(_string(run.get("run_key"), "reservation.run_key"))
    _require(len(set(keys)) == len(keys), "duplicate reservation run_key")
    _require(set(keys) == set(arrays), "reservation timing arrays do not match runs")
    _require(len(pair_entries) == 3, "reservation must contain three pairs")

    pair_specs = {}
    for entry in pair_entries:
        _require(isinstance(entry, dict), "reservation pair malformed")
        pair = _integer(entry.get("pair"), "reservation.pair")
        _require(pair in (1, 2, 3) and pair not in pair_specs, "reservation pairs must be exactly 1,2,3")
        baseline = _string(entry.get("baseline_run_key"), f"reservation.pair{pair}.baseline_run_key")
        candidate = _string(entry.get("candidate_run_key"), f"reservation.pair{pair}.candidate_run_key")
        _require(baseline in keys and candidate in keys, f"reservation pair {pair}: missing pair arm")
        _require(baseline != candidate, f"reservation pair {pair}: duplicate arm")
        pair_specs[pair] = (baseline, candidate)
    _require(sorted(pair_specs) == [1, 2, 3], "reservation pairs missing")

    runs_by_key = {}
    workload_hashes = set()
    all_workload_fields = []
    for run in runs:
        key = _string(run.get("run_key"), "reservation.run_key")
        reserved = _integer(run.get("reserved_decode_tokens"), f"{key}.reserved_decode_tokens")
        _require(reserved in RESERVED_TOKEN_SETTINGS, f"{key}: unsupported reserved token setting")
        pair = _integer(run.get("pair"), f"{key}.pair")
        _require(pair in (1, 2, 3), f"{key}: unexpected pair index")
        workload = _validate_workload_run(run.get("workload"), key, constant_input=True)
        _require(workload["mode"] == "closed_loop", f"{key}: reservation workload must be closed-loop")
        _require(workload["requested_requests"] == 160, f"{key}: reservation run must have 160 requests")
        _require(workload["concurrency"] == 32, f"{key}: reservation concurrency mismatch")
        server = _reservation_server(run.get("server"), reserved, key)
        queue_peak, peaks_by_engine, sample_counts, _ = _queue_stats(run.get("queue_series"), key)
        ttft_ms, itl_rows, itl_flat = _timing_arrays(
            arrays[key], workload["completed_requests"], workload["output_len"], key
        )
        metrics = _base_metrics(
            ttft_ms,
            itl_rows,
            itl_flat,
            workload["duration_s"],
            workload["total_output_tokens"],
            queue_peak,
            key,
        )
        record = {
            "run_key": key,
            "reserved_decode_tokens": reserved,
            "pair": pair,
            "requested_requests": workload["requested_requests"],
            "completed_requests": workload["completed_requests"],
            "workload": {
                "mode": workload["mode"],
                "offered_request_rate_per_s": workload["offered_request_rate_per_s"],
                "warmup_requests": workload["warmup_requests"],
                "seed": workload["seed"],
                "input_len": workload["input_len"],
                "output_len": workload["output_len"],
                "concurrency": workload["concurrency"],
                "input_lens": workload["input_lens"],
                "output_lens": workload["output_lens"],
                "workload_sha256": workload["workload_sha256"],
                "process_generation_stable": workload["process_generation_stable"],
            },
            "server": server,
            "queue": {
                "metric": QUEUE_METRIC,
                "peaks_by_engine": peaks_by_engine,
                "peak_requests": queue_peak,
                "sample_counts": sample_counts,
            },
            "metrics": metrics,
        }
        runs_by_key[key] = (record, workload)
        workload_hashes.add(workload["workload_sha256"])
        all_workload_fields.append(
            (
                workload["workload_sha256"],
                workload["mode"],
                workload["seed"],
                workload["warmup_requests"],
                workload["input_len"],
                workload["output_len"],
                workload["concurrency"],
                tuple(workload["input_lens"]),
                tuple(workload["output_lens"]),
            )
        )

    _require(len(workload_hashes) == 1, "reservation runs do not share one workload")
    _require(len(set(all_workload_fields)) == 1, "reservation runs have mismatched workload lengths")

    pairs_result = []
    pair_deltas: dict[str, list[float]] = {metric: [] for metric in RESERVATION_METRICS}
    total_requests = 0
    for pair in (1, 2, 3):
        baseline_key, candidate_key = pair_specs[pair]
        baseline_record, baseline_workload = runs_by_key[baseline_key]
        candidate_record, candidate_workload = runs_by_key[candidate_key]
        _require(
            baseline_record["pair"] == pair and candidate_record["pair"] == pair,
            f"reservation pair {pair}: pair index mismatch",
        )
        _require(
            baseline_record["reserved_decode_tokens"] == 512,
            f"reservation pair {pair}: baseline must be reserved=512",
        )
        _require(
            candidate_record["reserved_decode_tokens"] == 192,
            f"reservation pair {pair}: candidate must be reserved=192",
        )
        _require(
            baseline_workload["workload_sha256"] == candidate_workload["workload_sha256"],
            f"reservation pair {pair}: workload hash mismatch",
        )
        _require(
            baseline_workload["input_lens"] == candidate_workload["input_lens"],
            f"reservation pair {pair}: input lengths mismatch",
        )
        _require(
            baseline_workload["output_lens"] == candidate_workload["output_lens"],
            f"reservation pair {pair}: output lengths mismatch",
        )
        request_count = baseline_record["completed_requests"] + candidate_record["completed_requests"]
        _require(request_count == 320, f"reservation pair {pair}: request count must be 320")
        total_requests += request_count
        delta_percent = {}
        for metric in RESERVATION_METRICS:
            base = _number(baseline_record["metrics"][metric], f"reservation.pair{pair}.{metric}")
            cand = _number(candidate_record["metrics"][metric], f"reservation.pair{pair}.{metric}")
            _require(base != 0.0, f"reservation pair {pair}: zero baseline for {metric}")
            delta = (cand - base) / base * 100.0
            _require(math.isfinite(delta), f"reservation pair {pair}: non-finite delta for {metric}")
            delta_percent[metric] = delta
            pair_deltas[metric].append(delta)
        pairs_result.append(
            {
                "pair": pair,
                "baseline_run_key": baseline_key,
                "candidate_run_key": candidate_key,
                "request_count": request_count,
                "delta_percent": delta_percent,
            }
        )
    _require(total_requests == 960, "reservation paired request count must be 960")

    runs_result = [
        runs_by_key[key][0]
        for key in sorted(
            runs_by_key,
            key=lambda item: (
                runs_by_key[item][0]["pair"],
                0 if runs_by_key[item][0]["reserved_decode_tokens"] == 512 else 1,
            ),
        )
    ]
    by_reserved = {}
    for reserved in RESERVED_TOKEN_SETTINGS:
        selected = [record for record in runs_result if record["reserved_decode_tokens"] == reserved]
        selected.sort(key=lambda record: record["pair"])
        _require(len(selected) == 3, f"reservation reserved={reserved}: expected three runs")
        entry = {"samples": len(selected)}
        for metric in RESERVATION_METRICS:
            entry[metric] = _metric_summary(
                [
                    _number(record["metrics"][metric], f"reservation.{reserved}.{metric}")
                    for record in selected
                ],
                f"reservation.{reserved}.{metric}",
            )
        by_reserved[str(reserved)] = entry

    comparisons = {}
    for metric in RESERVATION_METRICS:
        base_points = by_reserved["512"][metric]["points"]
        cand_points = by_reserved["192"][metric]["points"]
        base_median = by_reserved["512"][metric]["median"]
        cand_median = by_reserved["192"][metric]["median"]
        _require(base_median != 0.0, f"reservation comparison {metric}: zero baseline")
        base_min, base_max = min(base_points), max(base_points)
        cand_min, cand_max = min(cand_points), max(cand_points)
        separated = cand_max < base_min or cand_min > base_max
        comparisons[metric] = {
            "reserved_512_median": base_median,
            "reserved_192_median": cand_median,
            "delta_percent": (cand_median - base_median) / base_median * 100.0,
            "reserved_512_min": base_min,
            "reserved_512_max": base_max,
            "reserved_192_min": cand_min,
            "reserved_192_max": cand_max,
            "ranges_overlap": not separated,
            "ranges_separated": separated,
            "reserved_512_points": list(base_points),
            "reserved_192_points": list(cand_points),
            "paired_delta_percent": list(pair_deltas[metric]),
        }

    return {
        "run_count": len(runs_result),
        "pair_count": len(pairs_result),
        "request_count": total_requests,
        "runs": runs_result,
        "pairs": pairs_result,
        "by_reserved_decode_tokens": by_reserved,
        "comparisons": comparisons,
    }


def _linear_fit(xs: list[float], ys: list[float]):
    _require(len(xs) == len(ys) and len(xs) >= 2, "fit requires at least two paired points")
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    denominator = sum((x - mean_x) ** 2 for x in xs)
    _require(denominator > 0.0, "fit requires non-constant x values")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
    intercept = mean_y - slope * mean_x
    ss_total = sum((y - mean_y) ** 2 for y in ys)
    ss_residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r_squared = 0.0 if ss_total == 0.0 else 1.0 - ss_residual / ss_total
    for value in (slope, intercept, r_squared):
        _require(math.isfinite(value), "fit produced a non-finite value")
    return intercept, slope, r_squared


def _analyze_hybrid(data_dir: pathlib.Path) -> dict:
    payload = json.loads((data_dir / "hybrid.json").read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), "hybrid data malformed")
    _require(
        payload.get("expected_prompt_lengths") == list(HYBRID_LENGTHS),
        "unexpected hybrid prompt lengths",
    )
    _require(
        payload.get("samples_per_length_per_run") == HYBRID_SAMPLES_PER_LENGTH,
        "unexpected hybrid samples per length",
    )
    runs = payload.get("runs")
    pair_entries = payload.get("pairs")
    _require(isinstance(runs, list) and isinstance(pair_entries, list), "hybrid runs/pairs missing")
    _require(len(runs) == 6, "hybrid must contain six valid runs")
    keys = []
    for run in runs:
        _require(isinstance(run, dict), "hybrid run malformed")
        keys.append(_string(run.get("run_key"), "hybrid.run_key"))
    _require(len(set(keys)) == len(keys), "duplicate hybrid run_key")
    _require(len(pair_entries) == 3, "hybrid must contain three pairs")

    pair_specs = {}
    for entry in pair_entries:
        _require(isinstance(entry, dict), "hybrid pair malformed")
        pair = _integer(entry.get("pair"), "hybrid.pair")
        _require(pair in (1, 2, 3) and pair not in pair_specs, "hybrid pairs must be exactly 1,2,3")
        coll = _string(entry.get("collocated_run_key"), f"hybrid.pair{pair}.collocated_run_key")
        disagg = _string(entry.get("disaggregated_run_key"), f"hybrid.pair{pair}.disaggregated_run_key")
        _require(coll in keys and disagg in keys, f"hybrid pair {pair}: missing pair arm")
        _require(coll != disagg, f"hybrid pair {pair}: duplicate arm")
        pair_specs[pair] = (coll, disagg)
    _require(sorted(pair_specs) == [1, 2, 3], "hybrid pairs missing")

    expected_counts = {str(length): HYBRID_SAMPLES_PER_LENGTH for length in HYBRID_LENGTHS}
    runs_by_key = {}
    for run in runs:
        key = _string(run.get("run_key"), "hybrid.run_key")
        topology = _string(run.get("topology"), f"{key}.topology")
        _require(topology in ("collocated", "disaggregated"), f"{key}: invalid topology")
        pair = _integer(run.get("pair"), f"{key}.pair")
        _require(pair in (1, 2, 3), f"{key}: unexpected pair index")
        sample_count = _integer(run.get("sample_count"), f"{key}.sample_count")
        _require(sample_count == 15, f"{key}: expected 15 samples")
        workload = _validate_workload_run(run.get("workload"), key, constant_input=False)
        _require(workload["mode"] == "closed_loop", f"{key}: hybrid workload must be closed-loop")
        _require(workload["requested_requests"] == 15, f"{key}: expected 15 requests")
        _require(workload["concurrency"] == 1, f"{key}: hybrid concurrency mismatch")
        counts = {}
        for length in workload["input_lens"]:
            label = str(length)
            counts[label] = counts.get(label, 0) + 1
        _require(counts == expected_counts, f"{key}: prompt length counts mismatch")
        prompt_counts = run["workload"].get("prompt_length_counts")
        _require(isinstance(prompt_counts, dict), f"{key}: prompt_length_counts missing")
        parsed_prompt_counts = {
            str(_string(name, f"{key}.prompt_length_counts")): _integer(
                value, f"{key}.prompt_length_counts"
            )
            for name, value in prompt_counts.items()
        }
        _require(parsed_prompt_counts == expected_counts, f"{key}: workload prompt length mismatch")
        server = _hybrid_server(run.get("server"), topology, key)
        manifest_sha = _string(run.get("manifest_sha256"), f"{key}.manifest_sha256")
        linked_sha = run.get("linked_control_manifest_sha256")
        if topology == "collocated":
            _require(linked_sha is None, f"{key}: collocated arm must not link a control manifest")
        else:
            linked_sha = _string(linked_sha, f"{key}.linked_control_manifest_sha256")
        ttft_ms, itl_rows, itl_flat = _timing_arrays(run, sample_count, workload["output_len"], key)
        metrics = _base_metrics(
            ttft_ms,
            itl_rows,
            itl_flat,
            workload["duration_s"],
            workload["total_output_tokens"],
            None,
            key,
        )
        median_ttft_by_length = {}
        samples_by_length = {}
        for length in HYBRID_LENGTHS:
            values = [
                ttft_ms[index] for index, value in enumerate(workload["input_lens"]) if value == length
            ]
            _require(len(values) == HYBRID_SAMPLES_PER_LENGTH, f"{key}: incomplete length {length}")
            median_ttft_by_length[str(length)] = statistics.median(values)
            samples_by_length[str(length)] = len(values)
        metrics["median_ttft_by_length_ms"] = median_ttft_by_length
        metrics["samples_by_length"] = samples_by_length
        record = {
            "run_key": key,
            "topology": topology,
            "pair": pair,
            "sample_count": sample_count,
            "workload": {
                "requested_requests": workload["requested_requests"],
                "completed_requests": workload["completed_requests"],
                "warmup_requests": workload["warmup_requests"],
                "seed": workload["seed"],
                "output_len": workload["output_len"],
                "concurrency": workload["concurrency"],
                "offered_request_rate_per_s": workload["offered_request_rate_per_s"],
                "input_lens": workload["input_lens"],
                "output_lens": workload["output_lens"],
                "prompt_length_counts": parsed_prompt_counts,
                "workload_sha256": workload["workload_sha256"],
                "process_generation_stable": workload["process_generation_stable"],
            },
            "server": server,
            "manifest_sha256": manifest_sha,
            "linked_control_manifest_sha256": linked_sha,
            "metrics": metrics,
        }
        runs_by_key[key] = record

    for pair in (1, 2, 3):
        coll_key, disagg_key = pair_specs[pair]
        coll = runs_by_key[coll_key]
        disagg = runs_by_key[disagg_key]
        _require(
            coll["topology"] == "collocated" and disagg["topology"] == "disaggregated",
            f"hybrid pair {pair}: topology mismatch",
        )
        _require(
            coll["pair"] == pair and disagg["pair"] == pair, f"hybrid pair {pair}: pair index mismatch"
        )
        _require(
            coll["workload"]["workload_sha256"] == disagg["workload"]["workload_sha256"],
            f"hybrid pair {pair}: workload hash mismatch",
        )
        _require(
            coll["workload"]["seed"] == disagg["workload"]["seed"], f"hybrid pair {pair}: seed mismatch"
        )
        _require(
            coll["workload"]["input_lens"] == disagg["workload"]["input_lens"],
            f"hybrid pair {pair}: prompt lengths mismatch",
        )
        _require(
            coll["workload"]["output_lens"] == disagg["workload"]["output_lens"],
            f"hybrid pair {pair}: output lengths mismatch",
        )
        _require(
            coll["workload"]["prompt_length_counts"] == disagg["workload"]["prompt_length_counts"],
            f"hybrid pair {pair}: prompt length counts mismatch",
        )
        _require(
            coll["workload"]["output_len"] == disagg["workload"]["output_len"],
            f"hybrid pair {pair}: output length mismatch",
        )
        _require(
            disagg["linked_control_manifest_sha256"] == coll["manifest_sha256"],
            f"hybrid pair {pair}: control manifest hash mismatch",
        )

    runs_result = [
        runs_by_key[key]
        for key in sorted(
            runs_by_key,
            key=lambda item: (
                runs_by_key[item]["pair"],
                0 if runs_by_key[item]["topology"] == "collocated" else 1,
            ),
        )
    ]

    by_length = {}
    for length in HYBRID_LENGTHS:
        label = str(length)
        coll_medians = []
        disagg_medians = []
        for pair in (1, 2, 3):
            coll_key, disagg_key = pair_specs[pair]
            coll_medians.append(runs_by_key[coll_key]["metrics"]["median_ttft_by_length_ms"][label])
            disagg_medians.append(runs_by_key[disagg_key]["metrics"]["median_ttft_by_length_ms"][label])
        paired_diffs = [disagg - coll for coll, disagg in zip(coll_medians, disagg_medians)]
        by_length[label] = {
            "collocated_run_medians_ms": coll_medians,
            "disaggregated_run_medians_ms": disagg_medians,
            "paired_differences_ms": paired_diffs,
            "collocated_median_ms": statistics.median(coll_medians),
            "disaggregated_median_ms": statistics.median(disagg_medians),
            "paired_difference_median_ms": statistics.median(paired_diffs),
            "paired_difference_min_ms": min(paired_diffs),
            "paired_difference_max_ms": max(paired_diffs),
        }

    paired_medians = [by_length[str(length)]["paired_difference_median_ms"] for length in HYBRID_LENGTHS]
    intercept, slope, r_squared = _linear_fit(
        [float(length) for length in HYBRID_LENGTHS], paired_medians
    )
    fit = {
        "prompt_lengths": list(HYBRID_LENGTHS),
        "paired_difference_medians_ms": paired_medians,
        "intercept_ms": intercept,
        "slope_ms_per_token": slope,
        "slope_ms_per_1000_tokens": slope * 1000.0,
        "r_squared": r_squared,
    }

    by_topology = {}
    for topology in ("collocated", "disaggregated"):
        selected = [record for record in runs_result if record["topology"] == topology]
        selected.sort(key=lambda record: record["pair"])
        _require(len(selected) == 3, f"hybrid {topology}: expected three runs")
        by_topology[topology] = {
            "samples": len(selected),
            "request_throughput_per_s": _metric_summary(
                [record["metrics"]["request_throughput_per_s"] for record in selected],
                f"hybrid.{topology}.request_throughput_per_s",
            ),
            "e2e_proxy_p50_ms": _metric_summary(
                [record["metrics"]["e2e_proxy_p50_ms"] for record in selected],
                f"hybrid.{topology}.e2e_proxy_p50_ms",
            ),
        }

    return {
        "run_count": len(runs_result),
        "pair_count": len(pair_specs),
        "sample_count": sum(record["sample_count"] for record in runs_result),
        "expected_prompt_lengths": list(HYBRID_LENGTHS),
        "samples_per_length_per_run": HYBRID_SAMPLES_PER_LENGTH,
        "runs": runs_result,
        "by_length": by_length,
        "paired_difference_fit": fit,
        "by_topology": by_topology,
    }


def _assert_finite_json(value, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"{path}: dictionary key must be a string")
            _assert_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{index}]")
    elif isinstance(value, bool) or value is None or isinstance(value, str):
        return
    elif isinstance(value, (int, float)):
        _require(math.isfinite(float(value)), f"{path}: non-finite result value")
    else:
        raise ValueError(f"{path}: non-JSON-serializable result value")


def analyze(data: pathlib.Path) -> dict:
    """Compute the finite, JSON-serializable analysis result from a data directory."""
    data_dir = pathlib.Path(data)
    _require(data_dir.is_dir(), f"data directory not found: {data_dir}")
    loads = _analyze_loads(data_dir)
    reservation = _analyze_reservation(data_dir)
    hybrid = _analyze_hybrid(data_dir)
    dataset = {
        "load_count": (
            len(loads["closed_loop"]["per_load"])
            + len(loads["offered_rate"]["per_load"])
            + len(loads["prefix"]["per_load"])
        ),
        "closed_loop_load_count": len(loads["closed_loop"]["per_load"]),
        "offered_rate_load_count": len(loads["offered_rate"]["per_load"]),
        "prefix_load_count": len(loads["prefix"]["per_load"]),
        "reservation_run_count": reservation["run_count"],
        "reservation_pair_count": reservation["pair_count"],
        "reservation_request_count": reservation["request_count"],
        "hybrid_run_count": hybrid["run_count"],
        "hybrid_pair_count": hybrid["pair_count"],
        "hybrid_sample_count": hybrid["sample_count"],
        "hybrid_prompt_length_count": len(hybrid["expected_prompt_lengths"]),
    }
    result = {
        "dataset": dataset,
        "loads": loads,
        "reservation": reservation,
        "hybrid": hybrid,
    }
    _assert_finite_json(result)
    json.dumps(result, allow_nan=False)
    return result
