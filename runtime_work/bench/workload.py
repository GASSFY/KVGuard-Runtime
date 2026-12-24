"""T21 fixed-seed workload generator for short/long/mixed/refresh-conflict/capacity sets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SCENARIOS = ("short", "long", "mixed", "refresh_conflict", "capacity")

BASE_ROWS = {
    "short": [
        {"rid": "short_0", "P": 160, "M": 32, "arrival_ns": 0},
        {"rid": "short_1", "P": 160, "M": 32, "arrival_ns": 50_000_000},
        {"rid": "short_2", "P": 160, "M": 32, "arrival_ns": 100_000_000},
        {"rid": "short_3", "P": 160, "M": 32, "arrival_ns": 150_000_000},
    ],
    "long": [
        {"rid": "long_0", "P": 2080, "M": 769, "arrival_ns": 0},
        {"rid": "long_1", "P": 2207, "M": 769, "arrival_ns": 100_000_000},
    ],
    "mixed": [
        {"rid": "short_a", "P": 160, "M": 32, "arrival_ns": 0},
        {"rid": "long_a", "P": 2080, "M": 769, "arrival_ns": 20_000_000},
        {"rid": "short_b", "P": 160, "M": 32, "arrival_ns": 80_000_000},
        {"rid": "long_b", "P": 2207, "M": 769, "arrival_ns": 120_000_000},
    ],
    "refresh_conflict": [
        {"rid": "A", "P": 2080, "M": 769, "arrival_ns": 0},
        {"rid": "B", "P": 2207, "M": 769, "arrival_ns": 127_000_000},
    ],
    "capacity": [
        {"rid": "cap_8224", "P": 8224, "M": 16, "arrival_ns": 0},
        {"rid": "cap_16416", "P": 16416, "M": 16, "arrival_ns": 100_000_000},
        {"rid": "cap_32800", "P": 32800, "M": 16, "arrival_ns": 200_000_000},
    ],
}


def generate_workload(scenario: str, *, seed: int = 0, jitter_ns: int = 0,
                      output_path: str | Path | None = None) -> list[dict]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose {SCENARIOS}")
    rng = random.Random(seed)
    rows = []
    for spec in BASE_ROWS[scenario]:
        P = int(spec["P"])
        M = int(spec["M"])
        if P < 32 or M < 1:
            raise ValueError("invalid base row")
        prompt = "x" * P  # ByteTokenizer counts UTF-8 bytes = exact P for HTTP validation
        jitter = rng.randint(-jitter_ns, jitter_ns) if jitter_ns else 0
        arrival = max(0, int(spec["arrival_ns"]) + jitter)
        rows.append({
            "rid": spec["rid"],
            "prompt_fixture": prompt,
            "prompt_len": P,
            "max_new": M,
            "arrival_ns": arrival,
            "arrival_ms": arrival / 1e6,
            "scenario": scenario,
            "seed": seed,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "tokenizer": "ByteTokenizer (fake CPU serving tokenizer; real HF tokenizer unavailable)",
        })
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                       encoding="utf-8")
    return rows


def workload_digest(rows: list[dict]) -> str:
    canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter-ns", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    rows = generate_workload(args.scenario, seed=args.seed, jitter_ns=args.jitter_ns,
                             output_path=args.output)
    print(json.dumps({"scenario": args.scenario, "rows": len(rows),
                      "digest": workload_digest(rows), "output": args.output},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
