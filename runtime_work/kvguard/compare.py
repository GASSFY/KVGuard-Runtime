"""T04 numerical regression comparator with ordered stages and minimal first failure."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_THRESHOLDS = {
    "codes": {"exact": True},
    "offsets": {"exact": True},
    "reconstruct": {"exact": True},
    "attention": {"atol": 0.005, "rtol": 0.01},
    "logits": {"exact": True},
    "token_id": {"exact": True},
}


def _stats(ref: np.ndarray, cand: np.ndarray) -> dict:
    diff = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    worst = int(np.argmax(diff)) if diff.size else 0
    coords = tuple(int(x) for x in np.unravel_index(worst, diff.shape)) if diff.size else ()
    denom = float(np.linalg.norm(ref.astype(np.float64)))
    rel_l2 = float(np.linalg.norm(diff)) / denom if denom > 0 else (0.0 if max_abs == 0 else float("inf"))
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "worst_index": worst,
        "worst_coord": list(coords),
        "ref_nonfinite": int((~np.isfinite(ref.astype(np.float64))).sum()),
        "cand_nonfinite": int((~np.isfinite(cand.astype(np.float64))).sum()),
    }


def compare_values(name: str, ref, cand, rule: dict) -> dict:
    ref_arr = np.asarray(ref)
    cand_arr = np.asarray(cand)
    result = {"name": name, "rule": rule}
    if ref_arr.shape != cand_arr.shape:
        result.update(ok=False, reason="shape_mismatch",
                      ref_shape=list(ref_arr.shape), cand_shape=list(cand_arr.shape))
        return result
    if ref_arr.size == 0:
        result.update(ok=True, stats=_stats(ref_arr, cand_arr))
        return result
    stats = _stats(ref_arr, cand_arr)
    result["stats"] = stats
    if stats["ref_nonfinite"] or stats["cand_nonfinite"]:
        result.update(ok=False, reason="nonfinite")
        return result
    if rule.get("exact"):
        same = np.array_equal(ref_arr, cand_arr)
        result.update(ok=bool(same), reason=None if same else "exact_mismatch")
        return result
    atol = float(rule.get("atol", 0.0))
    rtol = float(rule.get("rtol", 0.0))
    diff = np.abs(ref_arr.astype(np.float64) - cand_arr.astype(np.float64))
    tol = atol + rtol * np.abs(ref_arr.astype(np.float64))
    ok = bool((diff <= tol).all())
    if not ok:
        bad = np.argwhere(diff > tol)
        result["first_bad_coord"] = [int(x) for x in bad[0]]
    result.update(ok=ok, reason=None if ok else "tolerance_exceeded")
    return result


def _key(record: dict) -> tuple:
    return (str(record["stage"]), int(record.get("layer", -1)),
            int(record.get("step", 0)), str(record.get("tag", "")))


def compare_records(ref_records: list[dict], cand_records: list[dict],
                    thresholds: dict | None = None,
                    out_dir: str | Path | None = None) -> dict:
    """Compare ordered checkpoint records, stopping at the first error and saving repro."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    cand_by_key = {}
    for record in cand_records:
        key = _key(record)
        if key in cand_by_key:
            return {"ok": False, "first_failure": {"reason": "duplicate_candidate_key", "key": list(key)},
                    "checked": 0}
        cand_by_key[key] = record
    ref_keys = [_key(r) for r in ref_records]
    if len(set(ref_keys)) != len(ref_keys):
        raise ValueError("reference records contain duplicate keys")
    candidate_extra = set(cand_by_key) - set(ref_keys)
    if candidate_extra:
        first_extra = sorted(candidate_extra, key=str)[0]
        return {"ok": False, "first_failure": {"reason": "unexpected_candidate_key",
                                               "key": list(first_extra)}, "checked": 0}
    checked = 0
    for ref_record in ref_records:
        key = _key(ref_record)
        stage = key[0]
        if key not in cand_by_key:
            return {"ok": False, "checked": checked,
                    "first_failure": {"reason": "missing_candidate_key", "key": list(key)}}
        cand_record = cand_by_key[key]
        rule = thresholds.get(stage, {"exact": True})
        outcome = compare_values(stage, ref_record["value"], cand_record["value"], rule)
        checked += 1
        if not outcome["ok"]:
            failure = {
                "reason": outcome["reason"],
                "key": list(key),
                "stage": stage,
                "layer": key[1],
                "step": key[2],
                "tag": key[3],
                "rule": rule,
                "stats": outcome.get("stats"),
            }
            if "ref_shape" in outcome:
                failure["ref_shape"] = outcome["ref_shape"]
                failure["cand_shape"] = outcome["cand_shape"]
            if "first_bad_coord" in outcome:
                failure["first_bad_coord"] = outcome["first_bad_coord"]
            if out_dir is not None:
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                np.savez(
                    out / "first_failure.npz",
                    reference=np.asarray(ref_record["value"]),
                    candidate=np.asarray(cand_record["value"]),
                )
                (out / "first_failure.json").write_text(
                    json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                failure["saved_to"] = str(out)
            return {"ok": False, "checked": checked, "first_failure": failure}
    return {"ok": True, "checked": checked, "first_failure": None}


def freeze_thresholds(samples_by_stage: dict, path: str | Path) -> dict:
    """Freeze noise-based thresholds from repeated reference-only runs before candidates."""
    frozen = {}
    for stage, values in samples_by_stage.items():
        arrs = [np.asarray(v, dtype=np.float64) for v in values]
        max_abs = 0.0
        max_rel = 0.0
        top1_diff = 0
        for i in range(len(arrs)):
            for j in range(i + 1, len(arrs)):
                stats = _stats(arrs[i], arrs[j])
                max_abs = max(max_abs, stats["max_abs"])
                max_rel = max(max_rel, stats["rel_l2"])
                if arrs[i].ndim == 1 and arrs[i].size:
                    top1_diff = max(top1_diff, int(int(np.argmax(arrs[i])) != int(np.argmax(arrs[j]))))
        frozen[stage] = {
            "noise_max_abs": max_abs,
            "noise_rel_l2": max_rel,
            "noise_top1_diff": top1_diff,
            "atol": max_abs * 1.5,
            "rtol": max_rel * 1.5 if max_rel > 0 else 0.0,
            "based_on_runs": len(arrs),
            "frozen": True,
        }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return frozen


def load_thresholds(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("threshold file is empty or malformed")
    for stage, entry in data.items():
        if not isinstance(entry, dict) or not entry.get("frozen"):
            raise ValueError(f"stage {stage!r} thresholds are not frozen")
    return data
