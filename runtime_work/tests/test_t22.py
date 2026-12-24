"""T22 CPU tests: report validation, event-only summary rebuild, digest checks, README/docs."""
from __future__ import annotations

import json
import os
import shutil

import pytest

from runtime_work.bench.report import (
    build_report,
    compare_rebuilt_summary,
    load_run,
    rebuild_summary_from_events,
)
from runtime_work.bench.reproduce import (
    ReproduceError,
    verify_run,
    write_reproduce_script,
)
from runtime_work.bench.summary import compute_metrics
from runtime_work.bench.manifest import (
    REQUIRED_MANIFEST_KEYS,
    validate_manifest,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _write_run(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    manifest = {
        "schema_version": 1, "run_id": "fixture_run", "created_utc": "2026-01-01T00:00:00Z",
        "time_unit": {"wall_clock": "seconds"}, "git_head": "abc123", "git_dirty": [],
        "deps": {"torch": "2.11.0+cu128", "triton": "3.6.0",
                 "transformers": "4.57.6", "numpy": "2.4.6"},
        "device": {"status": "存在", "note": "simulated fixture"},
        "config": {"model": "m", "seed": 0, "budget": {"max_actions": 2}},
        "seed": 0, "command": "python -m fixture",
        "inputs": {},
        "backend": {"default": "legacy"},
        "invalid_conclusions": ["fixture 仅验证报告生成，不代表 GPU 性能"],
    }
    validate_manifest(manifest)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {"model": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "seed": 0,
              "budget": {"max_actions": 2, "token_budget": 4096}}
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rows = [{"rid": "A", "prompt_fixture": "p" * 40, "prompt_len": 40, "max_new": 3,
             "arrival_ns": 0}]
    (run / "workload.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    requests = [{
        "rid": "A", "request_id": "A", "phase": "RELEASED", "slot": 0, "generation": 1,
        "P": 32, "W": 2, "L": 34, "emitted": 3, "max_new": 3, "boundary": 544,
        "cancelled": False, "final_reason": "max_new", "arrival_ns": 1000,
        "outputs": [1, 2, 3],
    }]
    (run / "requests.jsonl").write_text(json.dumps(requests[0]) + "\n")
    events = [
        {"run": "fixture_run", "request": "A", "phase": "arrival", "monotonic_ns": 1000},
        {"run": "fixture_run", "request": "A", "phase": "admit", "monotonic_ns": 1100,
         "slot": 0, "generation": 1},
        {"run": "fixture_run", "request": "A", "phase": "prefill", "monotonic_ns": 1200,
         "pair_id": 1, "bytes_delta": 10},
        {"run": "fixture_run", "request": "A", "phase": "commit", "monotonic_ns": 1600,
         "pair_id": 1, "action_kind": "PREFILL", "L": 32},
        {"run": "fixture_run", "request": "A", "phase": "decode", "monotonic_ns": 2000,
         "pair_id": 2, "bytes_delta": 5},
        {"run": "fixture_run", "request": "A", "phase": "commit", "monotonic_ns": 2100,
         "pair_id": 2, "action_kind": "DECODE", "L": 33},
        {"run": "fixture_run", "request": "A", "phase": "decode", "monotonic_ns": 2200,
         "pair_id": 3, "bytes_delta": 5},
        {"run": "fixture_run", "request": "A", "phase": "commit", "monotonic_ns": 2300,
         "pair_id": 3, "action_kind": "DECODE", "L": 34},
        {"run": "fixture_run", "request": "A", "phase": "free", "monotonic_ns": 2500,
         "slot": 0, "generation": 1, "bytes_delta": -5},
        {"run": "fixture_run", "request": "A", "phase": "finish", "monotonic_ns": 2600},
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    memory = [{"phase": "sealed", "allocated_bytes": 1024, "max_memory_allocated_bytes": 4096,
               "cache": 2048, "workspace": 512, "model": 16384, "shared": 256}]
    (run / "memory.jsonl").write_text(json.dumps(memory[0]) + "\n")
    samples = [{"stage": "attention", "metric": "max_abs", "reference": 0.0, "candidate": 0.002}]
    (run / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n")
    (run / "summary.csv").write_text(
        "rid,arrival_ns,planned_send_ns,actual_send_ns,completion_ns,outputs,status,"
        "finish_reason,success,rejected,cancelled,timeout,ttft_s,tpot_s\n"
        "A,1000,1000,1000,2500,3,200,length,True,False,False,False,6e-07,3.5e-07\n"
    )
    (run / "reproduce.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    return run, manifest, config, events, requests


def test_cpu_report_validation_and_missing_fields_fail(tmp_path):
    run, manifest, config, events, requests = _write_run(tmp_path)
    loaded = load_run(run)
    assert loaded["manifest"]["run_id"] == "fixture_run"
    assert len(loaded["events"]) == len(events)

    # Removing required manifest field must fail, not silently default.
    bad = tmp_path / "bad_manifest"
    shutil.copytree(run, bad)
    broken = dict(manifest)
    broken.pop("git_head")
    (bad / "manifest.json").write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(Exception):
        load_run(bad)
    with pytest.raises(Exception):
        verify_run(bad, repo_root=REPO_ROOT)

    # Removing required config field must fail.
    bad_cfg = tmp_path / "bad_cfg"
    shutil.copytree(run, bad_cfg)
    cfg = dict(config)
    cfg.pop("seed")
    (bad_cfg / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(Exception):
        load_run(bad_cfg)

    # Removing required event field must fail in reconstruction.
    bad_events = [dict(e) for e in events]
    bad_events[0].pop("monotonic_ns")
    with pytest.raises(Exception):
        rebuild_summary_from_events(bad_events, requests)


def test_cpu_rebuild_summary_from_events_and_report_html(tmp_path):
    run, manifest, config, events, requests = _write_run(tmp_path)
    rebuilt = rebuild_summary_from_events(events, requests)
    rec = rebuilt["records"][0]
    assert rec["outputs"] == 3
    assert rec["event_times_ns"] == [1600, 2100, 2300]
    assert rebuilt["metrics"]["ttft_s"] == pytest.approx(600 / 1e9)
    assert rebuilt["metrics"]["tpot_s"] == pytest.approx(350 / 1e9)
    assert rebuilt["metrics"]["success_count"] == 1
    old_summary = {"requests": requests}
    # Compare against old summary fields supplied directly (incl. old event times).
    old_summary["requests"][0].update(
        event_times_ns=rec["event_times_ns"],
        ttft_s=600 / 1e9, tpot_s=350 / 1e9,
    )
    assert compare_rebuilt_summary(old_summary, rebuilt) == []
    broken_old = {"requests": [dict(old_summary["requests"][0], emitted=2)]}
    diffs = compare_rebuilt_summary(broken_old, rebuilt)
    assert diffs and diffs[0]["field"] == "outputs"

    html = build_report(run)
    for heading in ("1. 测了什么", "2. 约束是什么", "3. 峰值在哪", "4. 谁在等待",
                    "5. 模型质量有何变化", "6. 吞吐与 P99 对照", "7. 哪些结论不成立"):
        assert heading in html
    for token in ("fixture_run", "4096", "sealed", "A", "attention", "N/A"):
        assert token in html
    positions = [html.index(h) for h in ("1. 测了什么", "2. 约束是什么", "3. 峰值在哪",
                                         "4. 谁在等待", "5. 模型质量有何变化",
                                         "6. 吞吐与 P99 对照")]
    assert positions == sorted(positions)
    # Missing optional evidence is rendered as N/A, not fabricated numbers.
    empty = tmp_path / "empty_run"
    shutil.copytree(run, empty)
    for name in ("memory.jsonl", "samples.jsonl", "summary.csv"):
        (empty / name).write_text("", encoding="utf-8")
    html_empty = build_report(empty)
    assert "N/A" in html_empty


def test_cpu_reproduce_digest_check_and_script(tmp_path):
    run, manifest, config, events, requests = _write_run(tmp_path)
    input_file = tmp_path / "input.txt"
    input_file.write_text("v1", encoding="utf-8")
    import hashlib
    sha = hashlib.sha256(b"v1").hexdigest()
    manifest["inputs"] = {"input.txt": {"status": "present", "sha256": sha, "bytes": 2}}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = verify_run(run, repo_root=tmp_path)
    assert result["ok"] is True and result["inputs_verified"] == 1
    input_file.write_text("v2", encoding="utf-8")
    with pytest.raises(ReproduceError):
        verify_run(run, repo_root=tmp_path)
    input_file.unlink()
    with pytest.raises(ReproduceError):
        verify_run(run, repo_root=tmp_path)

    script = write_reproduce_script(run, tmp_path / "generated_reproduce.sh")
    assert script.exists() and os.access(script, os.X_OK)
    text = script.read_text(encoding="utf-8")
    assert "runtime_work.bench.reproduce --verify-only" in text
    assert "fixture_run" in text and "runtime_work/runs" in text
    with pytest.raises(FileExistsError):
        write_reproduce_script(run, tmp_path / "generated_reproduce.sh")
