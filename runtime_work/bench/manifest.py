"""Exclusive run directories, input digests and manifest validation."""
from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "run_id",
    "created_utc",
    "time_unit",
    "git_head",
    "git_dirty",
    "deps",
    "device",
    "config",
    "seed",
    "command",
    "inputs",
    "backend",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file missing: {path}")
    return _file_sha256(path)


def digest_inputs(root: str | Path, relative_paths) -> dict:
    """Return present/missing status and sha256 for each relative input path."""
    root = Path(root)
    out = {}
    for rel in relative_paths:
        path = root / rel
        if path.is_file():
            out[rel] = {
                "status": "present",
                "sha256": _file_sha256(path),
                "bytes": path.stat().st_size,
            }
        else:
            out[rel] = {"status": "missing", "sha256": None, "bytes": None}
    return out


def verify_inputs(root: str | Path, recorded: dict) -> dict:
    """Recompute digests and report missing or changed inputs without mutating anything."""
    root = Path(root)
    report = {}
    for rel, info in recorded.items():
        path = root / rel
        recorded_sha = info.get("sha256") if isinstance(info, dict) else None
        if not path.is_file():
            report[rel] = {
                "status": "missing",
                "changed": recorded_sha is not None,
                "sha256": None,
            }
            continue
        actual = _file_sha256(path)
        report[rel] = {
            "status": "present",
            "changed": actual != recorded_sha,
            "sha256": actual,
        }
    return report


def create_run(
    runs_root: str | Path,
    run_id: str | None = None,
    *,
    now: datetime | None = None,
    token: str | None = None,
) -> tuple[Path, str]:
    """Create an exclusive UTC-named run directory; refuses an existing name."""
    runs_root = Path(runs_root)
    now = now or datetime.now(timezone.utc)
    if run_id is None:
        token = token or secrets.token_hex(3)
        run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{token}"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / run_id
    # exist_ok=False guarantees a same-name run can never be overwritten.
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir, run_id


def validate_manifest(manifest: dict) -> None:
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"Manifest missing required keys: {missing}")


def write_manifest(run_dir: str | Path, manifest: dict, *, overwrite: bool = False) -> Path:
    validate_manifest(manifest)
    path = Path(run_dir) / "manifest.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {path}")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path
