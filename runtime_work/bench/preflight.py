"""T00 read-only baseline: environment, inputs, prior check and exclusive run manifest."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from runtime_work.bench.manifest import (
    create_run,
    digest_inputs,
    validate_manifest,
    write_manifest,
)

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
TARGET_SECTION_ENTRIES = (
    "cot_kvguard/presets.py",
    "cot_kvguard/cot_kvguard.py",
    "cot_kvguard/online_paged_quant.py",
    "bench/efficiency/policy_bridge.py",
    "bench/efficiency/refresh_stream.py",
    "cot_kvguard/kernels/mixed_stream.py",
    "bench/efficiency/stream_rollout.py",
    "tests/test_policy_bridge.py",
    "tests/test_mixed_stream.py",
    "tests/test_refresh_attention.py",
    "paper/内核冻结.md",
)
ASSET_ENTRIES = (
    "results/freeze/sealed.pt",
    "results/aime60_round1/bf16/aime2025_1.json",
    "artifacts/offline_head_prior.pt",
    "configs/offline_head_prior.json",
    "data/baseline_100.json",
    "requirements.txt",
    "pyproject.toml",
)
DISTRIBUTIONS = ("torch", "triton", "transformers", "numpy", "pytest")
DEFAULT_CONFIG = {
    "model": MODEL_NAME,
    "sink": 32,
    "page_size": 128,
    "chunk": 4,
    "alpha": 1.0,
    "k_target_bits": 2.453125,
    "v_target_bits": 2.5,
    "target_data_bits": 2.4765625,
    "decode_tokens": 2048,
    "policy": "CoT-KVGuard-all-sealed-2.48",
}


def _run(command: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _git_state(root: Path) -> dict:
    code, head, err = _run(["git", "rev-parse", "HEAD"], root)
    if code != 0:
        raise RuntimeError(f"git rev-parse HEAD failed: {err.strip()}")
    code, status, err = _run(["git", "--no-optional-locks", "status", "--short"], root)
    if code != 0:
        raise RuntimeError(f"git status failed: {err.strip()}")
    dirty = [line for line in status.splitlines() if line.strip()]
    return {"git_head": head.strip(), "git_dirty": dirty, "git_dirty_flag": bool(dirty)}


def _dependency_versions() -> dict:
    versions = {}
    for name in DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _declared_requirements(root: Path) -> dict:
    path = root / "requirements.txt"
    if not path.is_file():
        return {"status": "missing", "lines": []}
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"status": "present", "lines": lines}


def _environment_notes(deps: dict, declared: dict) -> list[str]:
    notes = []
    if deps.get("pytest") is None:
        notes.append("pytest 未安装于当前解释器；不自动安装")
    if deps.get("transformers") is None:
        notes.append("transformers 未安装")
    elif not deps["transformers"].startswith("4."):
        notes.append(f"transformers={deps['transformers']} 不符合声明范围 transformers>=4.51,<5")
    if deps.get("torch") is None:
        notes.append("torch 未安装")
    if declared.get("status") == "missing":
        notes.append("requirements.txt 缺失")
    return notes


def _model_cache_candidates() -> list[Path]:
    candidates = []
    for base in (
        os.environ.get("HF_HOME"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
    ):
        if base:
            candidates.extend([Path(base) / "models", Path(base) / "hub", Path(base)])
    candidates.extend(
        [
            Path("/mnt/data/hemengzhao/huggingface/models"),
            Path("/mnt/data/hemengzhao/huggingface/hub"),
            Path.home() / ".cache/huggingface/hub",
            Path("/mnt/data/ices204_hf_cache/hub"),
        ]
    )
    seen = []
    for path in candidates:
        if path not in seen:
            seen.append(path)
    return seen


def find_model_cache(model_name: str = MODEL_NAME) -> dict:
    dirname = "models--" + model_name.replace("/", "--")
    searched = []
    for base in _model_cache_candidates():
        searched.append(str(base))
        candidate = base / dirname
        snapshots = candidate / "snapshots"
        if snapshots.is_dir():
            refs = candidate / "refs" / "main"
            revision = refs.read_text().strip() if refs.is_file() else None
            return {
                "status": "存在",
                "path": str(candidate),
                "revision": revision,
                "searched": searched,
            }
    return {"status": "缺失", "path": None, "revision": None, "searched": searched}


def _prior_check(root: Path) -> dict:
    sealed_path = root / "results/freeze/sealed.pt"
    control_path = root / "artifacts/offline_head_prior.pt"
    result = {
        "sealed": {
            "path": "results/freeze/sealed.pt",
            "status": "缺失" if not sealed_path.is_file() else "存在",
            "kind": None,
            "shape": None,
            "model": None,
            "valid_all_sealed": False,
        },
        "control": {
            "path": "artifacts/offline_head_prior.pt",
            "status": "缺失" if not control_path.is_file() else "存在",
            "kind": None,
            "shape": None,
            "model": None,
        },
    }
    if not control_path.is_file() and not sealed_path.is_file():
        return result
    try:
        import torch

        from cot_kvguard.offline_prior import load_prior_artifact
    except Exception as exc:  # report, never install
        result["error"] = f"{type(exc).__name__}: {exc}"
        for item in result.values():
            if isinstance(item, dict) and item.get("status") == "存在":
                item["status"] = "未核实"
        return result
    for key, path in (("sealed", sealed_path), ("control", control_path)):
        if not path.is_file():
            continue
        try:
            prior, meta = load_prior_artifact(path)
            result[key].update(
                kind=meta.get("kind"),
                shape=list(prior.shape),
                model=meta.get("model"),
            )
            if key == "sealed":
                valid = (
                    meta.get("kind") == "all_sealed"
                    and meta.get("model") == MODEL_NAME
                    and list(prior.shape) == [32, 8]
                    and bool(prior.isfinite().all())
                    and bool(prior.min() >= 0)
                    and bool(prior.max() > 0)
                )
                result[key]["valid_all_sealed"] = valid
        except Exception as exc:
            result[key]["status"] = "未核实"
            result[key]["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _gpu_state(root: Path) -> dict:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        code, out, err = _run(command, root)
    except FileNotFoundError:
        return {"status": "未核实", "gpus": [], "error": "nvidia-smi missing", "processes": []}
    if code != 0:
        return {"status": "未核实", "gpus": [], "error": err.strip(), "processes": []}
    gpus = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 5:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mib": int(parts[2]),
                    "memory_used_mib": int(parts[3]),
                    "memory_free_mib": int(parts[4]),
                }
            )
    proc_code, proc_out, _ = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        root,
    )
    processes = []
    if proc_code == 0:
        for line in proc_out.splitlines():
            if not line.strip():
                continue
            pid, rest = line.split(",", 1)
            name, used = [part.strip() for part in rest.rsplit(",", 1)]
            processes.append({"pid": int(pid), "process_name": name, "used_memory_mib": int(used) if used.isdecimal() else None})
    return {"status": "存在", "gpus": gpus, "processes": processes, "tensors_allocated": False}


def _lock_state(root: Path) -> dict:
    locks = []
    for path in root.rglob("*.lock"):
        if ".git" in path.parts:
            continue
        locks.append(str(path.relative_to(root)))
    return {"status": "未发现锁" if not locks else "发现锁", "locks": sorted(locks)}


def collect_baseline(root: str | Path) -> dict:
    root = Path(root).resolve()
    entries = list(TARGET_SECTION_ENTRIES) + list(ASSET_ENTRIES)
    digests = digest_inputs(root, entries)
    table = []
    for rel in entries:
        status = "存在" if digests[rel]["status"] == "present" else "缺失"
        table.append({"path": rel, "status": status})
    model_cache = find_model_cache()
    table.append({"path": f"model_cache:{MODEL_NAME}", "status": model_cache["status"]})
    prior = _prior_check(root)
    for key in ("sealed", "control"):
        table.append({"path": prior[key]["path"], "status": prior[key]["status"]})
    gpu = _gpu_state(root)
    table.append({"path": "gpu:nvidia-smi", "status": gpu["status"]})
    locks = _lock_state(root)
    deps = _dependency_versions()
    declared = _declared_requirements(root)
    git_state = _git_state(root)
    notes = _environment_notes(deps, declared)
    return {
        "pwd": str(root),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "git": git_state,
        "deps": deps,
        "declared_requirements": declared,
        "environment_notes": notes,
        "table": table,
        "inputs": digests,
        "model_cache": model_cache,
        "prior_check": prior,
        "device": {
            **gpu,
            "authorized_single_gpu": True,
            "note": "用户已授权单卡串行；T00 仅查询不分配张量",
        },
        "locks": locks,
        "now_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def build_manifest(baseline: dict, run_id: str, command: list[str], created_utc: str) -> dict:
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_utc": created_utc,
        "time_unit": {
            "wall_clock": "seconds",
            "monotonic_clock": "nanoseconds",
            "gpu_event": "milliseconds",
        },
        "git_head": baseline["git"]["git_head"],
        "git_dirty": baseline["git"]["git_dirty"],
        "python": baseline["python"],
        "deps": baseline["deps"],
        "declared_requirements": baseline["declared_requirements"],
        "device": baseline["device"],
        "config": DEFAULT_CONFIG,
        "seed": 0,
        "command": shlex.join(command),
        "inputs": baseline["inputs"],
        "prior_check": baseline["prior_check"],
        "model_cache": baseline["model_cache"],
        "backend": {
            "default": "legacy",
            "mask16": "not_implemented",
            "note": "T00 不分发内核，默认沿用原 MixedStream/RefreshCache 路径",
        },
    }
    validate_manifest(manifest)
    return manifest


def format_table(table: list[dict]) -> str:
    lines = ["| 入口 / 资产 | 状态 |", "| --- | --- |"]
    for row in table:
        lines.append(f"| {row['path']} | {row['status']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--runs-dir", default="runtime_work/runs")
    parser.add_argument("--create-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    baseline = collect_baseline(root)
    payload = {
        "entries": baseline["table"],
        "git": baseline["git"],
        "python": baseline["python"],
        "deps": baseline["deps"],
        "environment_notes": baseline["environment_notes"],
        "prior_check": baseline["prior_check"],
        "model_cache": baseline["model_cache"],
        "device": baseline["device"],
    }
    if args.create_run:
        created = datetime.fromisoformat(baseline["now_utc"].replace("Z", "+00:00"))
        runs_root = root / args.runs_dir
        run_dir, run_id = create_run(runs_root, now=created)
        created_utc = created.strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = build_manifest(
            baseline,
            run_id,
            [sys.executable, "-m", "runtime_work.bench.preflight", *sys.argv[1:]],
            created_utc,
        )
        manifest_path = write_manifest(run_dir, manifest)
        payload["run"] = {
            "run_id": run_id,
            "run_dir": str(run_dir.relative_to(root)),
            "manifest": str(manifest_path.relative_to(root)),
        }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_table(baseline["table"]))
        print()
        print(f"git HEAD: {baseline['git']['git_head']} dirty={baseline['git']['git_dirty']}")
        print(f"python: {baseline['python']['version']} ({baseline['python']['executable']})")
        print(f"deps: {json.dumps(baseline['deps'], sort_keys=True)}")
        for note in baseline["environment_notes"]:
            print(f"note: {note}")
        print("prior_check:", json.dumps(baseline["prior_check"], ensure_ascii=False, sort_keys=True))
        if "run" in payload:
            print("run:", json.dumps(payload["run"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
