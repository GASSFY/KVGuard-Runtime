"""T22 reproducibility verification and reproduce.sh generator."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import stat
from pathlib import Path

from runtime_work.bench.manifest import REQUIRED_MANIFEST_KEYS, validate_manifest, verify_inputs
from runtime_work.bench.report import ReportValidationError, load_run

REQUIRED_DEPS = ("torch", "triton", "transformers", "numpy")


class ReproduceError(RuntimeError):
    pass


def verify_run(run_dir: str | Path, *, repo_root: str | Path = ".",
               require_deps_match: bool = False) -> dict:
    run_dir = Path(run_dir)
    try:
        run = load_run(run_dir)
    except (ReportValidationError, ValueError) as exc:
        raise ReproduceError(f"run validation failed: {exc}") from exc
    manifest = run["manifest"]
    config = run["config"]
    root = Path(repo_root)
    drift = []
    missing = []
    for rel, info in manifest.get("inputs", {}).items():
        path = root / rel
        if info.get("status") == "present":
            if not path.is_file():
                missing.append(rel)
            elif path.stat().st_size != info.get("bytes"):
                drift.append({"path": rel, "reason": "size_changed"})
            else:
                report = verify_inputs(root, {rel: info})[rel]
                if report.get("changed"):
                    drift.append({"path": rel, "reason": "sha256_changed"})
    if drift or missing:
        raise ReproduceError(
            f"input digests do not match manifest: missing={missing} drift={drift}"
        )
    current_deps = {}
    mismatches = []
    for name in REQUIRED_DEPS:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        current_deps[name] = version
        recorded = manifest.get("deps", {}).get(name)
        if require_deps_match and recorded is not None and version != recorded:
            mismatches.append({"dep": name, "recorded": recorded, "current": version})
    if mismatches:
        raise ReproduceError(f"dependency mismatch: {mismatches}")
    return {
        "ok": True,
        "run_id": manifest["run_id"],
        "repo_root": str(root.resolve()),
        "inputs_verified": len(manifest.get("inputs", {})),
        "deps_recorded": manifest.get("deps", {}),
        "deps_current": current_deps,
        "config_keys": sorted(config),
    }


def write_reproduce_script(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    run = load_run(run_dir)
    manifest = run["manifest"]
    out = Path(output_path) if output_path is not None else Path(run_dir) / "reproduce.sh"
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing script: {out}")
    root = Path(__file__).resolve().parents[2]
    script = f"""#!/usr/bin/env bash
set -euo pipefail
cd "{root}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m runtime_work.bench.reproduce --verify-only --run-dir "{run_dir}"
NEW_RUN=$(python -c "from pathlib import Path; from runtime_work.bench.manifest import create_run; d,_=create_run(Path('runtime_work/runs')); print(d)")
echo "verified inputs/deps for run {manifest['run_id']}; new empty run directory: $NEW_RUN"
echo "original manifest command: {manifest.get('command', 'N/A')}"
# Complete the experiment only on authorized resources; do not fabricate missing model/prior.
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script, encoding="utf-8")
    out.chmod(out.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--require-deps-match", action="store_true")
    args = parser.parse_args(argv)
    result = verify_run(args.run_dir, repo_root=args.repo_root,
                        require_deps_match=args.require_deps_match)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
