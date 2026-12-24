"""T20 events.jsonl -> Chrome Trace JSON, single HTML timeline and delayed-reclaim diagnosis."""
from __future__ import annotations

import html
import json
from pathlib import Path

MODES = ("simulated", "diagnostic", "throughput", "loadtest")
SUBMIT_PHASES = {"prefill", "decode", "pack_group", "free"}
PHASE_POOL = {"decode": "cache", "pack_group": "staging", "free": "cache"}


def load_events(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _norm_phase(event: dict) -> str:
    return str(event.get("phase", "unknown"))


def _event_pool(event: dict) -> str:
    return str(event.get("pool") or PHASE_POOL.get(_norm_phase(event), "workspace"))


def _pair_windows(events: list[dict]) -> list[dict]:
    by_pair = {}
    for event in events:
        pid = event.get("pair_id")
        if pid is None:
            continue
        by_pair.setdefault((event.get("request"), str(pid)), []).append(event)
    windows = []
    for (request, pair_id), group in sorted(by_pair.items(), key=lambda kv: str(kv[0])):
        group.sort(key=lambda e: e.get("monotonic_ns", 0))
        submits = [e for e in group if _norm_phase(e) in SUBMIT_PHASES]
        commits = [e for e in group if _norm_phase(e) == "commit"]
        if submits and commits:
            start = submits[0]
            end = commits[-1]
            windows.append({
                "request": request,
                "pair_id": pair_id,
                "phase": _norm_phase(start),
                "slot": start.get("slot"),
                "generation": start.get("generation"),
                "step": start.get("step"),
                "L": start.get("L"),
                "start_ns": int(start.get("monotonic_ns", 0)),
                "end_ns": int(end.get("monotonic_ns", 0)),
                "bytes_delta": int(start.get("bytes_delta", 0)),
                "stream": start.get("stream", "unknown"),
            })
    return windows


def events_to_chrome_trace(events: list[dict], output_path: str | Path, *,
                           mode: str = "simulated", diagnostic_sync: bool = False,
                           loadtest: bool = False) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    events = sorted(events, key=lambda e: int(e.get("monotonic_ns", 0)))
    origin = min((int(e.get("monotonic_ns", 0)) for e in events), default=0)
    trace_events = [{
        "name": "process_name", "ph": "M", "pid": 1,
        "args": {"name": f"kvguard/{mode}"},
    }, {
        "name": "mode_banner", "ph": "i", "s": "g", "pid": 1,
        "ts": 0.0,
        "args": {"mode": mode, "simulated": mode == "simulated",
                 "diagnostic_sync": bool(diagnostic_sync), "loadtest": bool(loadtest)},
    }]
    request_index = {}
    for window in _pair_windows(events):
        request = window["request"]
        if request not in request_index:
            request_index[request] = len(request_index) + 1
        trace_events.append({
            "name": f"{window['phase']}:{request}",
            "cat": "action",
            "ph": "X",
            "pid": 1,
            "tid": request_index[request],
            "ts": (window["start_ns"] - origin) / 1000.0,
            "dur": max(0, window["end_ns"] - window["start_ns"]) / 1000.0,
            "args": {
                "request": request,
                "pair_id": window["pair_id"],
                "slot": window["slot"],
                "generation": window["generation"],
                "phase": window["phase"],
                "step": window["step"],
                "L": window["L"],
                "bytes_delta": window["bytes_delta"],
                "simulated": mode == "simulated",
            },
        })
    pool_cumulative: dict[str, int] = {}
    for event in events:
        phase = _norm_phase(event)
        request = event.get("request")
        if request not in request_index:
            request_index[request] = len(request_index) + 1
        delta = int(event.get("bytes_delta", 0))
        pool = _event_pool(event)
        pool_cumulative[pool] = pool_cumulative.get(pool, 0) + delta
        ts = (int(event.get("monotonic_ns", 0)) - origin) / 1000.0
        trace_events.append({
            "name": phase,
            "cat": "instant",
            "ph": "i",
            "s": "t",
            "pid": 1,
            "tid": request_index[request],
            "ts": ts,
            "args": {
                "request": request,
                "slot": event.get("slot"),
                "generation": event.get("generation"),
                "phase": phase,
                "step": event.get("step"),
                "L": event.get("L"),
                "pool": pool,
                "bytes_delta": delta,
                "pool_cumulative_bytes": pool_cumulative[pool],
                "reason": event.get("reason"),
                "page": event.get("page"),
                "ticket": event.get("ticket"),
                "pair_id": event.get("pair_id"),
                "simulated": mode == "simulated",
                "diagnostic_sync": bool(diagnostic_sync),
                "loadtest": bool(loadtest),
            },
        })
    trace_events.append({
        "name": "pool_bytes_summary", "ph": "M", "pid": 1,
        "args": {"pool_cumulative_bytes": pool_cumulative},
    })
    payload = {
        "traceEvents": trace_events,
        "displayTimeUnit": "ns",
        "otherData": {
            "mode": mode,
            "simulated": mode == "simulated",
            "diagnostic_sync": bool(diagnostic_sync),
            "loadtest": bool(loadtest),
            "pool_cumulative_bytes": pool_cumulative,
            "time_unit": "Chrome ts/dur microseconds derived from monotonic_ns",
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def diagnose_reclaim_delay(events: list[dict]) -> dict | None:
    """From an abnormal trace locate request, page, submit ticket and delayed reclaim reason."""
    by_request: dict[str, list[dict]] = {}
    for event in sorted(events, key=lambda e: int(e.get("monotonic_ns", 0))):
        by_request.setdefault(str(event.get("request")), []).append(event)
    for request, group in by_request.items():
        cancel = next((e for e in group if _norm_phase(e) in
                       ("cancel", "cancelling", "abort", "disconnect", "slow_consumer")), None)
        free = next((e for e in group if _norm_phase(e) == "free"), None)
        if cancel is None or free is None:
            continue
        cancel_ns = int(cancel.get("monotonic_ns", 0))
        free_ns = int(free.get("monotonic_ns", 0))
        if free_ns <= cancel_ns:
            continue
        waits = [e for e in group
                 if cancel_ns <= int(e.get("monotonic_ns", 0)) <= free_ns
                 and _norm_phase(e) in ("retire_wait", "stale_callback", "event_pending")]
        cause = None
        page = None
        ticket = None
        for event in group:
            if event.get("page") is not None:
                page = event.get("page")
            if event.get("ticket") is not None and ticket is None:
                ticket = event.get("ticket")
        if waits:
            detail = waits[-1]
            cause = detail.get("reason") or _norm_phase(detail)
            if detail.get("page") is not None:
                page = detail.get("page")
            if detail.get("ticket") is not None:
                ticket = detail.get("ticket")
        else:
            cause = free.get("reason") or "pending_gpu_event_or_retire_queue"
        return {
            "request": request,
            "slot": free.get("slot", cancel.get("slot")),
            "generation": free.get("generation", cancel.get("generation")),
            "page": page,
            "ticket": ticket,
            "cancel_ns": cancel_ns,
            "free_ns": free_ns,
            "delay_ns": free_ns - cancel_ns,
            "reason": cause,
        }
    return None


def events_to_html(events: list[dict], output_path: str | Path, *,
                   title: str = "KVGuard timeline", mode: str = "simulated",
                   diagnostic_sync: bool = False, loadtest: bool = False,
                   plans: list[dict] | None = None, diagnosis: dict | None = None) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    events = sorted(events, key=lambda e: int(e.get("monotonic_ns", 0)))
    origin = min((int(e.get("monotonic_ns", 0)) for e in events), default=0)
    end = max((int(e.get("monotonic_ns", 0)) for e in events), default=0)
    span = max(end - origin, 1)
    requests = sorted({str(e.get("request")) for e in events})
    diagnosis = diagnosis if diagnosis is not None else diagnose_reclaim_delay(events)

    rows = []
    for request in requests:
        group = [e for e in events if str(e.get("request")) == request]
        segments = []
        for e in group:
            ts = int(e.get("monotonic_ns", 0))
            left = 100.0 * (ts - origin) / span
            color = "#e15759" if _norm_phase(e) in ("cancel", "cancelling", "stale_callback",
                                                     "slow_consumer", "error") else "#4e79a7"
            if _norm_phase(e) in ("free", "finish"):
                color = "#59a14f"
            label = html.escape(_norm_phase(e))
            segments.append(
                f'<span class="mark" style="left:{left:.3f}%;background:{color}" '
                f'title="{label} t={ts} slot={e.get("slot")} gen={e.get("generation")} '
                f'L={e.get("L")} bytes={e.get("bytes_delta")} reason={e.get("reason")} '
                f'page={e.get("page")} ticket={e.get("ticket")}"></span>'
            )
        phases = sorted({_norm_phase(e) for e in group})
        cancelled = any(_norm_phase(e) in ("cancel", "cancelling") for e in group)
        rows.append(
            "<tr><td>" + html.escape(request) + "</td>"
            f"<td>{'是' if cancelled else '否'}</td>"
            "<td>" + html.escape(", ".join(phases)) + "</td>"
            "<td><div class='track'>" + "".join(segments) + "</div></td></tr>"
        )

    pool_deltas: dict[str, list[tuple[int, int]]] = {}
    for e in events:
        delta = int(e.get("bytes_delta", 0))
        if delta == 0 and e.get("pool") is None:
            continue
        pool_deltas.setdefault(_event_pool(e), []).append((int(e.get("monotonic_ns", 0)), delta))
    pool_rows = []
    for pool, series in sorted(pool_deltas.items()):
        cumulative = 0
        points = []
        for ts, delta in series:
            cumulative += delta
            points.append(f"{ts}:{delta:+d} (cum={cumulative})")
        pool_rows.append(f"<tr><td>{html.escape(pool)}</td><td>{len(series)}</td>"
                         f"<td>{cumulative}</td><td>{html.escape(', '.join(points))}</td></tr>")
    pool_table = "\n".join(pool_rows) if pool_rows else "<tr><td colspan='4'>N/A</td></tr>"

    plan_rows = []
    for plan in plans or []:
        rnd = plan.get("round", "N/A")
        selected = ", ".join(
            f"{a.get('request_id')}:{a.get('kind')}" for a in plan.get("actions", [])
        ) or "N/A"
        decisions = plan.get("decisions") or []
        skipped = "; ".join(
            f"{d.get('rid')}:{d.get('kind')}:{d.get('reason')}"
            for d in decisions if not d.get("selected")
        ) or "N/A"
        plan_rows.append(f"<tr><td>{rnd}</td><td>{html.escape(selected)}</td>"
                         f"<td>{html.escape(skipped)}</td></tr>")
    plans_table = "\n".join(plan_rows) if plan_rows else "<tr><td colspan='3'>N/A</td></tr>"

    diag_html = (
        "<pre>" + html.escape(json.dumps(diagnosis, ensure_ascii=False, indent=2)) + "</pre>"
        if diagnosis else "<p>N/A</p>"
    )
    badges = [f"mode={mode}"]
    if diagnostic_sync:
        badges.append("diagnostic_sync=true")
    if loadtest:
        badges.append("loadtest=true")
    doc = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#1f2328}}
.badge{{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:4px;background:#eaeef2}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #d0d7de;padding:6px;text-align:left;vertical-align:top}}
.track{{position:relative;height:18px;background:#f6f8fa;min-width:320px}}
.mark{{position:absolute;top:2px;width:6px;height:14px;border-radius:2px}}
pre{{background:#f6f8fa;padding:10px;overflow:auto}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div>{' '.join(f'<span class="badge">{html.escape(b)}</span>' for b in badges)}</div>
<p>时间窗（ns）：{origin} → {end}；事件数：{len(events)}；请求数：{len(requests)}</p>
<h2>按请求阶段与取消</h2>
<table><tr><th>request</th><th>cancelled</th><th>phases</th><th>timeline</th></tr>
{''.join(rows) if rows else '<tr><td colspan="4">N/A</td></tr>'}
</table>
<h2>按池字节变化</h2>
<table><tr><th>pool</th><th>events</th><th>cumulative_bytes</th><th>changes</th></tr>
{pool_table}
</table>
<h2>按调度轮 selected / skipped 与原因</h2>
<table><tr><th>round</th><th>selected</th><th>skipped_reason</th></tr>
{plans_table}
</table>
<h2>异常回收诊断</h2>
{diag_html}
</body></html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return doc


def monitoring_overhead(run_fn, repeats: int = 5) -> dict:
    """Compare monitoring disabled/enabled on the same callable; returns raw ns samples."""
    import time

    off, on = [], []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        run_fn(False)
        off.append(time.perf_counter_ns() - t0)
        t0 = time.perf_counter_ns()
        run_fn(True)
        on.append(time.perf_counter_ns() - t0)
    off.sort()
    on.sort()
    return {
        "repeats": repeats,
        "off_ns": off,
        "on_ns": on,
        "off_median_ns": off[len(off) // 2],
        "on_median_ns": on[len(on) // 2],
        "simulated_metric_warning": "overhead samples are local diagnostic; not GPU performance",
    }
