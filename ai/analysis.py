"""ASPIRE 2A+ Qwen3-235B. Keep exported goodput separate from the latency audit."""

import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median, quantiles

TTFT_MS = 3000
ITL_MS = 20
OUTPUT_TOKENS = 200
MIN_FRACTION = 0.90


def number(x, name):
    if type(x) not in (float, int) or not isfinite(x) or x < 0:
        raise ValueError(f"{name}: expected a finite, nonnegative number")
    return x


def classify(request):
    """One class per profiling request. Never infer success from missing data."""
    status = request["status"]
    if status in ("error", "cancelled", "overflow"):
        return status
    if status != "ok":
        raise ValueError(f"Unexpected request status: {status}")
    late = number(request["ttft_ms"], "TTFT") > TTFT_MS
    slow = number(request["itl_ms"], "request-average ITL") > ITL_MS
    if late and slow:
        return "both"
    return "ttft_only" if late else "itl_only" if slow else "good"


def distribution(values):
    if not values:
        return None
    cuts = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {"mean": fmean(values), "p50": cuts[49], "p95": cuts[94], "p99": cuts[98]}


def audit(requests):
    """Audit compact numeric records, not raw text or response bodies."""
    counts = Counter(
        dict.fromkeys(("good", "ttft_only", "itl_only", "both", "error", "cancelled", "overflow"), 0)
    )
    warmup = 0
    latency = {"ttft_ms": [], "itl_ms": []}
    lengths = {"input_tokens": [], "output_tokens": []}
    for index, row in enumerate(requests, 1):
        if row["index"] != index:
            raise ValueError(f"Record {index}: non-contiguous request index")
        if row["phase"] == "warmup":
            warmup += 1
            continue
        if row["phase"] != "profiling":
            raise ValueError("Unknown benchmark phase")
        category = classify(row)
        flag = row["exported_good"]
        if type(flag) is not int or flag != int(category == "good"):
            raise ValueError(f"Record {index}: latency/SLA flag mismatch")
        counts[category] += 1
        if row["status"] == "ok":
            for key in latency:
                latency[key].append(row[key])
            for key in lengths:
                if type(row[key]) is not int or row[key] < 0:
                    raise ValueError(f"Record {index}: invalid {key}")
                lengths[key].append(row[key])
    n = counts.total()
    if not n:
        raise ValueError("No profiling requests")
    return {
        "warmup": warmup,
        "profiling": n,
        "outcomes": dict(counts),
        "fraction": counts["good"] / n,
        "observed_tokens": {k: [min(v), max(v)] if v else None for k, v in lengths.items()},
        **{k: distribution(v) for k, v in latency.items()},
    }


def opening_wave(rows):
    """Split profiling by client events, never by export order, latency or load."""
    first_end = min(number(r["end_offset_ms"], "request end") for r in rows)
    first, later = [], []
    for r in rows:
        start = number(r["start_offset_ms"], "request start")
        if start >= r["end_offset_ms"]:
            raise ValueError("Request must end after it starts")
        (first if start < first_end else later).append(r)
    if min(r["start_offset_ms"] for r in first) != 0:
        raise ValueError("Offsets must start at the first profiling request")

    def summarize(group):
        ok = [r for r in group if r["status"] == "ok"]
        late = [r for r in ok if r["ttft_ms"] > TTFT_MS]
        return {
            "requests": len(group),
            "errors": len(group) - len(ok),
            "late": len(late),
            "slow": sum(r["itl_ms"] > ITL_MS for r in ok),
            "both": sum(r["itl_ms"] > ITL_MS for r in late),
            "max_ttft_ms": max((r["ttft_ms"] for r in ok), default=None),
        }

    gaps = {}
    for on_time, key in [(True, "on_time_start"), (False, "late_start")]:
        values = [
            r["itl_ms"] for r in first if r["status"] == "ok" and (r["ttft_ms"] <= TTFT_MS) == on_time
        ]
        gaps[key] = median(values) if values else None
    return {
        "first_end_ms": first_end,
        "launch_span_ms": max(r["start_offset_ms"] for r in first),
        "next_start_ms": min((r["start_offset_ms"] for r in later), default=None),
        "opening": summarize(first),
        "later": summarize(later),
        "opening_median_itl_ms": gaps,
    }


def score(row):
    """AIPerf's exported rate is authoritative; duration is not its denominator."""
    total, good = row["requests"], row["good"]
    if type(total) is not int or type(good) is not int or not 0 <= good <= total or not total:
        raise ValueError("Invalid aggregate counts")
    if not isclose(number(row["fraction"], "fraction"), good / total, abs_tol=1e-12):
        raise ValueError("Aggregate good fraction does not match counts")
    rate = number(row["exported_goodput_rps"], "goodput")
    if (good == 0) != (rate == 0):
        raise ValueError("Inconsistent good count and rate")
    # Endpoint timestamps have microsecond resolution. This is a consistency
    # check, not a replacement score or a claim about AIPerf internals.
    window = number(row["export_window_s"], "export interval")
    throughput = number(row["request_rate_rps"], "request rate")
    duration = number(row["reported_duration_s"], "benchmark duration")
    if not throughput or not duration or abs(total / throughput - window) > 1.01e-6:
        raise ValueError("Export window inconsistent with request throughput")
    if good and abs(good / rate - window) > 1.01e-6:
        raise ValueError("Export window inconsistent with goodput")
    return {
        **row,
        "meets_latency_sla": good / total >= MIN_FRACTION,
        "window_minus_duration_ms": (window - duration) * 1000,
        "good_tokens_s": rate * OUTPUT_TOKENS,
    }


def analyze(data: Path) -> dict:
    ledger = json.loads((data / "measurements.json").read_text(encoding="utf-8"))
    reference = score(ledger["organizer_reference"])
    results, details = {}, {}
    for entry in ledger["team"]:
        key = entry["name"]
        if not key.isascii() or not key.replace("-", "").isalnum() or key in results:
            raise ValueError(f"Invalid or repeated result name: {key}")
        results[key] = row = score(entry)
        if row["evidence"] == "aggregate":
            continue
        if row["evidence"] != "requests":
            raise ValueError("Unrecognized evidence type")
        with (data / (key + ".jsonl")).open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        details[key] = report = audit(records)
        report["timing"] = opening_wave([r for r in records if r["phase"] == "profiling"])
        if (
            report["profiling"] != row["requests"]
            or report["outcomes"]["good"] != row["good"]
            or report["warmup"] != row["warmup_requests"]
        ):
            raise ValueError(f"{key}: request totals differ from export")
        for metric in ("ttft_ms", "itl_ms"):
            if not isclose(report[metric]["mean"], row["mean_" + metric], abs_tol=1e-8):
                raise ValueError(f"{key}: latency average differs from export")
    if "presentation" not in details:
        raise ValueError("Missing presentation evidence")
    snapshots = json.loads((data / "decode_samples.json").read_text(encoding="utf-8"))
    prefill = json.loads((data / "prefill_samples.json").read_text(encoding="utf-8"))
    if not snapshots.keys() == details.keys() == prefill.keys():
        raise ValueError("Unmatched worker samples")
    for key, samples in snapshots.items():
        details[key]["decode_samples"] = samples
        details[key]["prefill_workers"] = [
            {
                "first_batch_second": min(s["second"] for s in worker),
                "peak_queue_seconds_0_to_2": max(
                    (s["queued"] for s in worker if 0 <= s["second"] <= 2), default=None
                ),
            }
            for worker in prefill[key]
        ]
    return {
        "organizer_reference": reference,
        "runs": results,
        "request_audit": details,
        "attempts_without_export": ledger["attempts_without_export"],
        "runs_meeting_latency_sla": sum(r["meets_latency_sla"] for r in results.values()),
        "presentation_vs_reference_pct": 100
        * (results["presentation"]["good_tokens_s"] / reference["good_tokens_s"] - 1),
        "limitations": [
            "Published goodput comparisons change several settings together.",
            "No official accuracy result or independent cluster rerun is inferred.",
            "Missing exports have no score; aggregate-only runs lack request audits.",
        ],
    }
