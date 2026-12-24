"""T13 deterministic replay harness for engine over JSONL workload rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.executor import FakeExecutor

REQUIRED_ROW_KEYS = ("rid", "prompt_fixture", "prompt_len", "max_new")


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(validate_row(row, line_no))
    if not rows:
        raise ValueError("workload file has no rows")
    modes = {("step" if "arrival_step" in row else "ns") for row in rows}
    if len(modes) != 1:
        raise ValueError("cannot mix arrival_step (step replay) and arrival_ns (wall-clock replay)")
    return rows


def validate_row(row: dict, line_no: int = 0) -> dict:
    if not isinstance(row, dict):
        raise ValueError(f"row {line_no}: expected JSON object")
    for key in REQUIRED_ROW_KEYS:
        if key not in row:
            raise ValueError(f"row {line_no}: missing required field {key!r}")
    if not isinstance(row["rid"], str) or not row["rid"]:
        raise ValueError(f"row {line_no}: rid must be non-empty string")
    if not isinstance(row["prompt_len"], int) or row["prompt_len"] < 32:
        raise ValueError(f"row {line_no}: prompt_len must be int >= 32")
    if not isinstance(row["max_new"], int) or row["max_new"] < 1:
        raise ValueError(f"row {line_no}: max_new must be int >= 1")
    has_step = "arrival_step" in row and row["arrival_step"] is not None
    has_ns = "arrival_ns" in row and row["arrival_ns"] is not None
    if has_step == has_ns:
        raise ValueError(f"row {line_no}: exactly one of arrival_step or arrival_ns required")
    arrival_key = "arrival_step" if has_step else "arrival_ns"
    if not isinstance(row[arrival_key], int) or row[arrival_key] < 0:
        raise ValueError(f"row {line_no}: {arrival_key} must be non-negative int")
    if "force_length" in row and row["force_length"] is not None:
        if not isinstance(row["force_length"], int) or row["force_length"] < 1:
            raise ValueError(f"row {line_no}: force_length must be positive int")
    if "cancel_trigger" in row and row["cancel_trigger"] is not None:
        if not isinstance(row["cancel_trigger"], int) or row["cancel_trigger"] < 1:
            raise ValueError(f"row {line_no}: cancel_trigger must be positive int")
    return row


def replay_rows(rows: list[dict], *, run_id: str = "replay", budget: dict | None = None,
                output_dir: str | Path | None = None, completion_order: str = "fifo",
                duration_fn=None, failure_fn=None, planner=None,
                max_slots: int = 16, max_active_requests: int | None = None) -> dict:
    modes = {("step" if "arrival_step" in row and row["arrival_step"] is not None else "ns") for row in rows}
    if len(modes) != 1:
        raise ValueError("cannot mix arrival_step and arrival_ns")
    mode = modes.pop()
    executor = FakeExecutor(duration_fn=duration_fn, failure_fn=failure_fn,
                            completion_order=completion_order)
    engine = Engine(executor, scheduler=planner, run_id=run_id, max_slots=max_slots,
                    max_active_requests=max_active_requests)

    def arrival_key(row):
        return row["arrival_step"] if mode == "step" else row["arrival_ns"]

    pending = sorted(rows, key=lambda row: (arrival_key(row), row["rid"]))
    index = 0
    now = arrival_key(pending[0]) if pending else 0
    max_rounds = 200000
    rounds = 0
    while index < len(pending) or engine._has_unfinished():
        if rounds >= max_rounds:
            raise RuntimeError("replay exceeded max rounds")
        while index < len(pending) and arrival_key(pending[index]) <= now:
            row = pending[index]
            engine.add(
                row["rid"], prompt_fixture=row["prompt_fixture"],
                prompt_len=row["prompt_len"], max_new=row["max_new"],
                arrival_step=row.get("arrival_step"), arrival_ns=row.get("arrival_ns"),
                force_length=row.get("force_length"),
                cancel_trigger=row.get("cancel_trigger"),
            )
            index += 1
        result = engine.tick(now_ns=now, budget=budget)
        rounds += 1
        progressed = any(result[key] for key in ("completed", "cancelled", "admitted", "submitted"))
        if not progressed:
            candidates = []
            if index < len(pending):
                candidates.append(arrival_key(pending[index]))
            nxt = engine.next_event_time()
            if nxt is not None:
                candidates.append(nxt)
            if not candidates:
                if engine._has_unfinished():
                    raise RuntimeError("replay deadlock: no runnable work and no future events")
                break
            chosen = min(candidates)
            if chosen <= now:
                # Zero-duration work completes on the next round at the same timestamp.
                if result["submitted"] or result["completed"]:
                    continue
                raise RuntimeError("replay stalled at current timestamp")
            now = chosen
    summary = engine.summary()
    summary["mode"] = mode
    summary["replay_rounds"] = rounds
    if output_dir is not None:
        files = engine.write_outputs(output_dir)
        summary["outputs"] = files
        manifest = {
            "run_id": run_id, "mode": mode, "rows": len(rows),
            "simulated": True, "budget": budget or {},
            "completion_order": completion_order,
        }
        (Path(output_dir) / "replay_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", default="replay")
    args = parser.parse_args(argv)
    rows = load_rows(args.input)
    summary = replay_rows(rows, run_id=args.run_id, output_dir=args.output_dir)
    print(json.dumps({
        "mode": summary["mode"], "rounds": summary["replay_rounds"],
        "requests": len(summary["requests"]), "outputs": summary.get("outputs"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
