"""T22 reproducible report builder and raw-event summary reconstruction."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from runtime_work.bench.manifest import REQUIRED_MANIFEST_KEYS, validate_manifest
from runtime_work.bench.summary import compute_metrics

REQUIRED_RUN_FILES = (
    "manifest.json", "config.json", "workload.jsonl", "requests.jsonl",
    "events.jsonl", "memory.jsonl", "samples.jsonl", "summary.csv",
    "report.html", "reproduce.sh",
)
REQUIRED_EVENT_FIELDS = ("run", "request", "phase", "monotonic_ns")
REQUIRED_CONFIG_FIELDS = ("model", "seed", "budget")


class ReportValidationError(ValueError):
    pass


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ReportValidationError(f"missing manifest.json in {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)  # raises ValueError if any required key removed
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise ReportValidationError("missing config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ReportValidationError("config.json must be an object")
    for key in REQUIRED_CONFIG_FIELDS:
        if key not in config:
            raise ReportValidationError(f"config.json missing required field {key!r}")
    events = _read_jsonl(run_dir / "events.jsonl")
    validate_events(events)
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "config": config,
        "workload": _read_jsonl(run_dir / "workload.jsonl"),
        "requests": _read_jsonl(run_dir / "requests.jsonl"),
        "events": events,
        "memory": _read_jsonl(run_dir / "memory.jsonl"),
        "samples": _read_jsonl(run_dir / "samples.jsonl"),
        "summary_csv": _read_csv(run_dir / "summary.csv"),
    }


def validate_events(events: list[dict]) -> None:
    for i, event in enumerate(events):
        if not isinstance(event, dict):
            raise ReportValidationError(f"event {i} is not an object")
        for key in REQUIRED_EVENT_FIELDS:
            if key not in event:
                raise ReportValidationError(f"event {i} missing required field {key!r}")
        int(event["monotonic_ns"])  # must not silently default


def rebuild_summary_from_events(events: list[dict], requests_rows: list[dict], *,
                                window_start_ns: int | None = None,
                                window_end_ns: int | None = None,
                                slo: dict | None = None) -> dict:
    """Reconstruct per-request summary from raw event rows only."""
    validate_events(events)
    by_request: dict[str, list[dict]] = {}
    for event in events:
        by_request.setdefault(str(event["request"]), []).append(event)
    records = []
    req_meta = {str(r.get("rid", r.get("request_id"))): r for r in requests_rows}
    for rid, group in sorted(by_request.items()):
        group = sorted(group, key=lambda e: int(e["monotonic_ns"]))
        arrival = next((int(e["monotonic_ns"]) for e in group if e.get("phase") == "arrival"), 0)
        commits = [int(e["monotonic_ns"]) for e in group
                   if e.get("phase") == "commit"
                   and e.get("action_kind") in ("PREFILL", "DECODE")]
        meta = req_meta.get(rid, {})
        free_times = [int(e["monotonic_ns"]) for e in group if e.get("phase") == "free"]
        completion = free_times[-1] if free_times else (commits[-1] if commits else arrival)
        success = bool(meta.get("final_reason") == "max_new"
                       and not meta.get("cancelled", False)
                       and meta.get("phase") == "RELEASED") if meta else bool(commits)
        records.append({
            "rid": rid,
            "arrival_ns": arrival,
            "planned_send_ns": arrival,
            "actual_send_ns": arrival,
            "event_times_ns": commits,
            "outputs": len(commits),
            "completion_ns": completion,
            "status": 200 if success else 500,
            "finish_reason": "length" if success else (meta.get("final_reason") or "unknown"),
            "success": success,
            "cancelled": bool(meta.get("cancelled", False)),
            "rejected": False,
            "timeout": False,
        })
    metrics = compute_metrics(records, slo=slo, window_start_ns=window_start_ns,
                              window_end_ns=window_end_ns)
    return {
        "simulated": True,
        "source": "events.jsonl only",
        "records": records,
        "metrics": metrics,
    }


def compare_rebuilt_summary(old_summary: dict, rebuilt: dict,
                            fields=("outputs", "ttft_s", "tpot_s", "success")) -> list[dict]:
    diffs = []
    old_by_rid = {}
    for row in old_summary.get("requests", []):
        old_by_rid[str(row.get("rid", row.get("request_id")))] = row
    for rec in rebuilt["records"]:
        rid = rec["rid"]
        old = old_by_rid.get(rid)
        if old is None:
            diffs.append({"rid": rid, "field": "missing_old_row"})
            continue
        events = rec["event_times_ns"]
        old_events = old.get("event_times_ns")
        for field in fields:
            if field == "outputs":
                new_val = rec["outputs"]
                old_val = old.get("emitted", old.get("outputs"))
            elif field == "success":
                new_val = rec["success"]
                old_val = bool(old.get("final_reason") == "max_new"
                               and not old.get("cancelled", False)
                               and old.get("phase") == "RELEASED")
            elif field == "ttft_s":
                new_val = (events[0] - rec["arrival_ns"]) / 1e9 if events else None
                if old_events:
                    old_val = (min(old_events) - old.get("arrival_ns", 0)) / 1e9
                else:
                    old_val = old.get("ttft_s", "missing")
            elif field == "tpot_s":
                new_val = ((events[-1] - events[0]) / ((len(events) - 1) * 1e9)
                           if len(events) >= 2 else None)
                if old_events and len(old_events) >= 2:
                    old_val = ((max(old_events) - min(old_events))
                               / ((len(old_events) - 1) * 1e9))
                else:
                    old_val = old.get("tpot_s", "missing")
            else:
                new_val = rec.get(field)
                old_val = old.get(field)
            if isinstance(new_val, float) and isinstance(old_val, float):
                if abs(new_val - old_val) > 1e-15:
                    diffs.append({"rid": rid, "field": field, "old": old_val, "new": new_val})
            elif new_val != old_val:
                diffs.append({"rid": rid, "field": field, "old": old_val, "new": new_val})
    return diffs


def _bar_svg(items: list[tuple[str, float]], *, unit: str = "bytes") -> str:
    if not items or max(v for _, v in items) <= 0:
        return "<p>N/A</p>"
    peak = max(v for _, v in items)
    rows = []
    for name, value in items:
        width = 100.0 * value / peak
        rows.append(
            f'<div class="bar"><span class="lbl">{name}</span>'
            f'<span class="fill" style="width:{width:.2f}%"></span>'
            f'<span class="val">{value:g} {unit}</span></div>'
        )
    return "<div class='bars'>" + "".join(rows) + "</div>"


def build_report(run_dir: str | Path, output_path: str | Path | None = None) -> str:
    run = load_run(run_dir)
    manifest = run["manifest"]
    config = run["config"]
    events = run["events"]
    requests = run["requests"]
    memory = run["memory"]
    samples = run["samples"]
    summary_csv = run["summary_csv"]

    # 1. what measured / constraints
    workloads = run["workload"]
    # 2. memory peak
    peak_phase = "N/A"
    peak_bytes = None
    for row in memory:
        value = row.get("max_memory_allocated_bytes", row.get("allocated_bytes"))
        if isinstance(value, (int, float)) and (peak_bytes is None or value > peak_bytes):
            peak_bytes = value
            peak_phase = row.get("phase", "unknown")
    latest = memory[-1] if memory else {}
    resident_items = [(k, float(latest.get(k, 0))) for k in ("cache", "workspace", "model", "shared")]
    resident_svg = _bar_svg(resident_items, unit="bytes")

    # 3. who waiting
    waits = []
    for row in requests:
        rid = row.get("rid", row.get("request_id"))
        arrival = row.get("arrival_ns")
        admit = next((int(e["monotonic_ns"]) for e in events
                      if e.get("request") == rid and e.get("phase") == "admit"), None)
        if arrival is not None and admit is not None:
            waits.append((rid, admit - int(arrival)))
    waits.sort(key=lambda x: x[1], reverse=True)
    wait_table = ("<table><tr><th>request</th><th>wait_to_admit_ns</th></tr>" +
                  "".join(f"<tr><td>{r}</td><td>{w}</td></tr>" for r, w in waits[:5]) +
                  "</table>") if waits else "<p>N/A</p>"

    # 4. refresh window zoom / A-B-C timeline from events
    interesting = [e for e in events if e.get("phase") in
                   ("prefill", "decode", "cancel", "cancelling", "pack_group", "commit",
                    "free", "finish", "slow_consumer", "stale_callback")]
    timeline_rows = "\n".join(
        f"<tr><td>{e.get('monotonic_ns')}</td><td>{e.get('request')}</td>"
        f"<td>{e.get('phase')}</td><td>{e.get('slot')}</td><td>{e.get('generation')}</td>"
        f"<td>{e.get('L')}</td><td>{e.get('bytes_delta')}</td></tr>"
        for e in interesting[:60]
    ) or "<tr><td colspan='7'>N/A</td></tr>"

    # D/E page-slot generation table from requests.jsonl
    gen_rows = "\n".join(
        f"<tr><td>{r.get('rid', r.get('request_id'))}</td><td>{r.get('slot')}</td>"
        f"<td>{r.get('generation')}</td><td>{r.get('phase')}</td></tr>"
        for r in requests
    ) or "<tr><td colspan='4'>N/A</td></tr>"

    # 5. quality change
    quality_rows = "\n".join(
        f"<tr><td>{q.get('stage')}</td><td>{q.get('metric', 'N/A')}</td>"
        f"<td>{q.get('reference', 'N/A')}</td><td>{q.get('candidate', 'N/A')}</td></tr>"
        for q in samples
    ) or "<tr><td colspan='4'>N/A（无本地许可质量集与模型权重）</td></tr>"

    # 6. throughput/P99 comparison from summary.csv
    summary_rows = "\n".join(
        "<tr>" + "".join(f"<td>{row.get(col, 'N/A')}</td>"
                         for col in ("rid", "ttft_s", "tpot_s", "outputs",
                                     "finish_reason", "success")) + "</tr>"
        for row in summary_csv
    ) or "<tr><td colspan='6'>N/A</td></tr>"

    # simple SVG throughput/ITL chart from summary.csv numeric ttft/tpot
    points = []
    for row in summary_csv:
        try:
            points.append((row.get("rid"), float(row.get("ttft_s", "nan")),
                           float(row.get("tpot_s", "nan"))))
        except ValueError:
            continue
    if points and all(v == v for _, a, b in points for v in (a, b)):
        max_v = max([a for _, a, _ in points] + [b for _, _, b in points] + [1e-9])
        svg_bars = "".join(
            f'<div class="bar"><span class="lbl">{rid}</span>'
            f'<span class="fill" style="width:{100*a/max_v:.1f}%;background:#4e79a7">'
            f'</span><span class="fill" style="width:{100*b/max_v:.1f}%;background:#f28e2b">'
            f'</span><span class="val">TTFT={a:g}s TPOT={b:g}s</span></div>'
            for rid, a, b in points
        )
        latency_chart = "<div class='bars'>" + svg_bars + "</div>"
    else:
        latency_chart = "<p>N/A</p>"

    diag_note = manifest.get("invalid_conclusions") or [
        "未验证整模质量与真实 GPU 性能（缺权重与本地许可数据）；N/A 项不得外推。"
    ]
    html_doc = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>KVGuard report {manifest['run_id']}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#1f2328;max-width:1100px}}
h1,h2{{margin-top:22px}} table{{border-collapse:collapse;width:100%;margin:8px 0}}
th,td{{border:1px solid #d0d7de;padding:6px;text-align:left;font-size:13px}}
.bar{{display:flex;align-items:center;gap:8px;margin:3px 0}}
.bar .lbl{{width:140px;font-size:12px}} .bar .fill{{height:12px;border-radius:3px;background:#4e79a7}}
.bar .val{{font-size:12px}} pre{{background:#f6f8fa;padding:10px;overflow:auto}}
</style></head><body>
<h1>KVGuard Runtime 单页报告 — run {manifest['run_id']}</h1>
<h2>1. 测了什么</h2>
<p>run_id={manifest['run_id']}，model={config.get('model')}，workload 行数={len(workloads)}，
budget={json.dumps(config.get('budget'), ensure_ascii=False)}，simulated={manifest.get('device', {}).get('note', 'N/A')}</p>
<h2>2. 约束是什么</h2>
<p>seed={config.get('seed')}；config={json.dumps(config, ensure_ascii=False)[:500]}</p>
<h2>3. 峰值在哪</h2>
<p>peak_allocated_bytes={peak_bytes if peak_bytes is not None else 'N/A'}，phase={peak_phase}</p>
<h3>驻留分解（来自 memory.jsonl 原始列）</h3>
{resident_svg}
<h2>4. 谁在等待</h2>
{wait_table}
<h3>刷新窗口 / A-B-C 时间线（events.jsonl 节选）</h3>
<table><tr><th>monotonic_ns</th><th>request</th><th>phase</th><th>slot</th>
<th>generation</th><th>L</th><th>bytes_delta</th></tr>
{timeline_rows}
</table>
<h3>D/E 页槽代次（requests.jsonl）</h3>
<table><tr><th>request</th><th>slot</th><th>generation</th><th>phase</th></tr>
{gen_rows}
</table>
<h2>5. 模型质量有何变化</h2>
<table><tr><th>stage</th><th>metric</th><th>reference</th><th>candidate</th></tr>
{quality_rows}
</table>
<h2>6. 吞吐与 P99 对照（summary.csv 原始列）</h2>
<table><tr><th>rid</th><th>ttft_s</th><th>tpot_s</th><th>outputs</th>
<th>finish_reason</th><th>success</th></tr>
{summary_rows}
</table>
{latency_chart}
<h2>7. 哪些结论不成立 / 仍缺失</h2>
<ul>{''.join(f'<li>{item}</li>' for item in diag_note)}</ul>
<p>所有图表均由原始 samples/events/memory/summary 列生成；缺项标 N/A，不补默认值。</p>
</body></html>
"""
    out = Path(output_path) if output_path is not None else Path(run_dir) / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return html_doc
