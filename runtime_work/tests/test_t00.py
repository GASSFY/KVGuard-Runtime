"""T00 CPU tests: digest drift, missing inputs, exclusive run dir, preflight table."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from runtime_work.bench.manifest import (
    create_run,
    digest_inputs,
    sha256_file,
    validate_manifest,
    verify_inputs,
    write_manifest,
)
from runtime_work.bench.preflight import (
    MODEL_NAME,
    build_manifest,
    collect_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cpu_missing_file_and_digest_change(tmp_path):
    target = tmp_path / "input.txt"
    target.write_text("v1", encoding="utf-8")
    first = sha256_file(target)
    recorded = digest_inputs(tmp_path, ["input.txt", "absent.txt"])
    assert recorded["input.txt"]["status"] == "present"
    assert recorded["input.txt"]["sha256"] == first
    assert recorded["absent.txt"]["status"] == "missing"
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "absent.txt")

    target.write_text("v2", encoding="utf-8")
    report = verify_inputs(tmp_path, recorded)
    assert report["input.txt"]["changed"] is True
    assert report["absent.txt"] == {"status": "missing", "changed": False, "sha256": None}

    target.unlink()
    report = verify_inputs(tmp_path, recorded)
    assert report["input.txt"]["status"] == "missing"
    assert report["input.txt"]["changed"] is True


def test_cpu_exclusive_run_and_manifest_guards(tmp_path):
    runs = tmp_path / "runs"
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    run_dir, run_id = create_run(runs, now=now, token="abc123")
    assert run_id == "20260102T030405Z_abc123"
    assert run_dir.is_dir()
    marker = run_dir / "keep.txt"
    marker.write_text("first", encoding="utf-8")

    with pytest.raises(FileExistsError):
        create_run(runs, run_id=run_id)
    assert marker.read_text(encoding="utf-8") == "first"

    with pytest.raises(ValueError):
        validate_manifest({"run_id": "only"})

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_utc": "2026-01-02T03:04:05Z",
        "time_unit": {"wall_clock": "seconds"},
        "git_head": "deadbeef",
        "git_dirty": [],
        "deps": {"torch": None},
        "device": {"status": "存在", "gpus": []},
        "config": {},
        "seed": 0,
        "command": "python -m test",
        "inputs": {},
        "backend": {"default": "legacy"},
    }
    path = write_manifest(run_dir, manifest)
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    with pytest.raises(FileExistsError):
        write_manifest(run_dir, manifest)
    changed = dict(manifest, seed=1)
    write_manifest(run_dir, changed, overwrite=True)
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 1


def test_cpu_preflight_table_and_manifest():
    baseline = collect_baseline(REPO_ROOT)
    statuses = {row["status"] for row in baseline["table"]}
    assert statuses <= {"存在", "缺失", "未核实"}
    by_path = {row["path"]: row["status"] for row in baseline["table"]}
    for rel in (
        "cot_kvguard/presets.py",
        "bench/efficiency/policy_bridge.py",
        "tests/test_policy_bridge.py",
    ):
        assert by_path[rel] == "存在"
        assert (REPO_ROOT / rel).is_file()
        assert baseline["inputs"][rel]["sha256"] and len(baseline["inputs"][rel]["sha256"]) == 64
    for rel in ("paper/内核冻结.md", "results/freeze/sealed.pt"):
        expected = "存在" if (REPO_ROOT / rel).is_file() else "缺失"
        assert by_path[rel] == expected

    control = baseline["prior_check"]["control"]
    if (REPO_ROOT / "artifacts/offline_head_prior.pt").is_file():
        assert control["shape"] == [32, 8]
        assert control["model"] == MODEL_NAME
        assert control["kind"] is None
        assert baseline["prior_check"]["sealed"]["valid_all_sealed"] is False

    assert by_path[f"model_cache:{MODEL_NAME}"] in {"存在", "缺失"}
    manifest = build_manifest(
        baseline,
        "test_run",
        ["python", "-m", "runtime_work.bench.preflight"],
        "2026-01-02T03:04:05Z",
    )
    validate_manifest(manifest)
    assert manifest["git_head"] == baseline["git"]["git_head"]
    assert manifest["device"]["tensors_allocated"] is False
