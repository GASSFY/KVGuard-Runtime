"""T21 metric definitions, P99/percentile, multi-round paired comparison and SLO freeze."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

NA = "N/A"
MIN_P99_SAMPLES = 100


def p99(values, *, unit_scale: float = 1.0, minimum_samples: int = MIN_P99_SAMPLES) -> dict:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {"p99": None, "insufficient": True, "samples": 0, "label": "insufficient(<%d samples)" % minimum_samples}
    if len(ordered) < minimum_samples:
        return {"p99": None, "insufficient": True, "samples": len(ordered),
                "label": f"insufficient(<{minimum_samples} samples)"}
    idx = max(0, math.ceil(0.99 * len(ordered)) - 1)
    return {"p99": ordered[idx] * unit_scale, "insufficient": False,
            "samples": len(ordered), "label": "ok"}


def compute_metrics(records: list[dict], *, slo: dict | None = None,
                    window_start_ns: int | None = None,
                    window_end_ns: int | None = None) -> dict:
    """Compute TTFT/TPOT/ITL/throughput/goodput from per-request wall-clock records (seconds)."""
    if not records:
        return {"n": 0, "ttft_s": NA, "tpot_s": NA, "itl_s": NA,
                "output_throughput_tok_s": 0.0, "goodput_req_s": 0.0,
                "p99_itl_s": NA, "p99_insufficient": True, "p99_samples": 0,
                "failures": 0, "rejected": 0, "cancelled": 0, "timeouts": 0,
                "success_count": 0, "slo_met_count": 0, "window_s": 0.0}
    ttft = []
    tpot = []
    all_itl = []
    worst_itl = []
    failures = rejected = cancelled = timeouts = success_count = slo_met = 0
    total_tokens = 0
    ends = []
    starts = []
    for rec in records:
        arrival = int(rec.get("arrival_ns", 0))
        events = sorted(int(x) for x in rec.get("event_times_ns", []))
        completion = int(rec.get("completion_ns", events[-1] if events else arrival))
        starts.append(int(rec.get("planned_send_ns", rec.get("actual_send_ns", arrival))))
        ends.append(completion)
        status = rec.get("status", 200)
        finish_reason = rec.get("finish_reason")
        success = bool(rec.get("success", status == 200 and finish_reason in ("length", "stop", None)))
        if rec.get("rejected") or status == 429:
            rejected += 1
        if rec.get("cancelled") or finish_reason in ("cancelled", "disconnect", "shutdown"):
            cancelled += 1
        if rec.get("timeout") or status == 504:
            timeouts += 1
        if not success:
            failures += 1
        outputs = int(rec.get("outputs", len([t for t in events if t > 0]) or 0))
        total_tokens += outputs if success else 0
        tpot_val = None
        intervals = []
        if events:
            first = events[0]
            ttft_val = (first - arrival) / 1e9
            ttft.append(ttft_val)
            if len(events) >= 2:
                tpot_val = (events[-1] - events[0]) / ((len(events) - 1) * 1e9)
                tpot.append(tpot_val)
            intervals = [(events[i + 1] - events[i]) / 1e9 for i in range(len(events) - 1)]
            all_itl.extend(intervals)
            if intervals:
                worst_itl.append(max(intervals))
        else:
            ttft_val = None
            tpot_val = None
        if success:
            success_count += 1
            if slo:
                ok = True
                if ttft_val is None:
                    ok = False
                else:
                    if "ttft_s" in slo and ttft_val > slo["ttft_s"]:
                        ok = False
                    if "tpot_s" in slo and tpot_val is not None and tpot_val > slo["tpot_s"]:
                        ok = False
                    if "itl_max_s" in slo and intervals and max(intervals) > slo["itl_max_s"]:
                        ok = False
                if ok:
                    slo_met += 1
            else:
                slo_met += 1
    if window_start_ns is None:
        window_start = min(starts) if starts else 0
    else:
        window_start = int(window_start_ns)
    if window_end_ns is None:
        window_end = max(ends) if ends else window_start
    else:
        window_end = int(window_end_ns)
    window_s = max(0, window_end - window_start) / 1e9
    p99_result = p99(all_itl)

    def median(values):
        if not values:
            return NA
        ordered = sorted(values)
        mid = len(ordered) // 2
        return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])

    return {
        "n": len(records),
        "ttft_s": median(ttft),
        "tpot_s": median(tpot),
        "itl_s": median(all_itl),
        "itl_intervals_s": sorted(all_itl),
        "worst_itl_s": max(worst_itl) if worst_itl else NA,
        "p99_itl_s": (p99_result["p99"] if p99_result["p99"] is not None
                      else (NA if p99_result["samples"] == 0 else p99_result["label"])),
        "p99_insufficient": p99_result["insufficient"],
        "p99_samples": p99_result["samples"],
        "output_throughput_tok_s": total_tokens / window_s if window_s > 0 else 0.0,
        "goodput_req_s": slo_met / window_s if window_s > 0 else 0.0,
        "success_count": success_count,
        "slo_met_count": slo_met,
        "failures": failures,
        "rejected": rejected,
        "cancelled": cancelled,
        "timeouts": timeouts,
        "window_s": window_s,
        "time_unit": "seconds",
    }


def freeze_slo(baseline_samples: list[dict], path: str | Path, *,
               factor: float = 1.25, note: str = "experimental baseline-calibrated SLO") -> dict:
    """Freeze experimental SLO thresholds from independent baseline runs before comparing."""
    if not baseline_samples:
        raise ValueError("baseline samples required")
    ttfts = [row["ttft_s"] for row in baseline_samples if isinstance(row.get("ttft_s"), (int, float))]
    tpots = [row["tpot_s"] for row in baseline_samples if isinstance(row.get("tpot_s"), (int, float))]
    itls = [row["worst_itl_s"] for row in baseline_samples if isinstance(row.get("worst_itl_s"), (int, float))]
    if not ttfts or not tpots or not itls:
        raise ValueError("baseline samples missing numeric latency values")

    def p95(vals):
        ordered = sorted(vals)
        return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]

    frozen = {
        "experimental": True,
        "frozen": True,
        "note": note,
        "factor": factor,
        "based_on_runs": len(baseline_samples),
        "ttft_s": p95(ttfts) * factor,
        "tpot_s": p95(tpots) * factor,
        "itl_max_s": p95(itls) * factor,
        "rule": "derived from baseline p95 * factor; experimental, not a business SLA",
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return frozen


def load_slo(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("frozen"):
        raise ValueError("SLO thresholds must be frozen before comparison")
    if not data.get("experimental"):
        raise ValueError("SLO must be explicitly marked experimental if calibrated")
    for key in ("ttft_s", "tpot_s", "itl_max_s"):
        if key not in data or not isinstance(data[key], (int, float)):
            raise ValueError(f"SLO missing numeric {key}")
    return data


def paired_policy_comparison(rounds: list[dict], baseline: str, candidate: str,
                             metric: str, *, minimum_rounds: int = 5) -> dict:
    """Compare paired per-round metric samples and report median/range/sample size."""
    if len(rounds) < minimum_rounds:
        raise ValueError(f"formal comparison needs >= {minimum_rounds} rounds, got {len(rounds)}")
    base_values = []
    cand_values = []
    diffs = []
    order_rotation = []
    for round_data in rounds:
        results = round_data["results"]
        if baseline not in results or candidate not in results:
            raise ValueError("round missing baseline or candidate results")
        if metric not in results[baseline] or metric not in results[candidate]:
            raise ValueError(f"round missing metric {metric}")
        b = float(results[baseline][metric])
        c = float(results[candidate][metric])
        base_values.append(b)
        cand_values.append(c)
        diffs.append(c - b)
        order_rotation.append(round_data.get("order"))

    def median(xs):
        ordered = sorted(xs)
        n = len(ordered)
        mid = n // 2
        return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])

    return {
        "metric": metric,
        "baseline": baseline,
        "candidate": candidate,
        "samples": len(rounds),
        "round_orders": order_rotation,
        "baseline_median": median(base_values),
        "candidate_median": median(cand_values),
        "baseline_range": [min(base_values), max(base_values)],
        "candidate_range": [min(cand_values), max(cand_values)],
        "paired_diffs": diffs,
        "paired_diff_median": median(diffs),
        "paired_diff_range": [min(diffs), max(diffs)],
        "note": "paired by identical arrival trajectory and workload digest",
    }


def write_summary_csv(records: list[dict], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rid", "arrival_ns", "planned_send_ns", "actual_send_ns", "completion_ns",
              "outputs", "status", "finish_reason", "success", "rejected", "cancelled",
              "timeout", "ttft_s", "tpot_s"]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            events = sorted(int(x) for x in rec.get("event_times_ns", []))
            arrival = int(rec.get("arrival_ns", 0))
            ttft = (events[0] - arrival) / 1e9 if events else NA
            tpot = ((events[-1] - events[0]) / ((len(events) - 1) * 1e9)
                    if len(events) >= 2 else NA)
            row = {k: rec.get(k, "") for k in fields}
            row["ttft_s"] = ttft
            row["tpot_s"] = tpot
            writer.writerow(row)
    return out
