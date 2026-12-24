"""T04 diagnostic vs throughput timing modes with separate sync overhead."""
from __future__ import annotations

import argparse
import json
import time


def profile_sequence(steps: list[str], *, mode: str, clock_ns=time.perf_counter_ns,
                     gpu_sync=None, step_costs_ns: int = 1000) -> dict:
    """Measure a sequence of steps without hiding diagnostic sync overhead.

    diagnostic: optional gpu_sync around every segment; sync cost counted separately.
    throughput: optional gpu_sync only at the outer measurement boundaries.
    """
    if mode not in ("diagnostic", "throughput"):
        raise ValueError("mode must be diagnostic or throughput")
    sync_calls = 0
    sync_overhead_ns = 0

    def _sync():
        nonlocal sync_calls, sync_overhead_ns
        if gpu_sync is None:
            return
        start = clock_ns()
        gpu_sync()
        sync_overhead_ns += clock_ns() - start
        sync_calls += 1

    start_total = clock_ns()
    segments = []
    if mode == "throughput":
        _sync()
    for name in steps:
        seg_start = clock_ns()
        if mode == "diagnostic":
            _sync()
        # Simulated compute block; no implicit global sync here.
        end_work = clock_ns() + step_costs_ns
        while clock_ns() < end_work:
            pass
        if mode == "diagnostic":
            _sync()
        seg_end = clock_ns()
        segments.append({"name": name, "wall_ns": seg_end - seg_start})
    if mode == "throughput":
        _sync()
    end_total = clock_ns()
    return {
        "mode": mode,
        "steps": list(steps),
        "total_wall_ns": end_total - start_total,
        "sync_calls": sync_calls,
        "sync_overhead_ns": sync_overhead_ns,
        "segments": segments,
        "note": "sync overhead reported separately; never added to segment work intervals",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("diagnostic", "throughput"), default="diagnostic")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args(argv)
    result = profile_sequence([f"decode_{i}" for i in range(args.steps)], mode=args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
