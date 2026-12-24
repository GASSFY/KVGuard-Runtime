"""T21 open-loop wall-clock load generator over local HTTP SSE and simulated policy rounds."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


async def _send_one(session: aiohttp.ClientSession, url: str, row: dict, *, t0_ns: int,
                    sem: asyncio.Semaphore, request_timeout_s: float,
                    concurrency_state: dict, model: str) -> dict:
    arrival_ns = int(row["arrival_ns"])
    planned_abs_ns = t0_ns + arrival_ns
    now_ns = time.monotonic_ns()
    if planned_abs_ns > now_ns:
        await asyncio.sleep((planned_abs_ns - now_ns) / 1e9)
    async with sem:
        actual_send_abs_ns = time.monotonic_ns()
        concurrency_state["active"] += 1
        concurrency_state["peak"] = max(concurrency_state["peak"], concurrency_state["active"])
        record = {
            "rid": row["rid"],
            "prompt_len": row["prompt_len"],
            "max_new": row["max_new"],
            "arrival_ns": arrival_ns,
            "planned_send_ns": arrival_ns,
            "actual_send_ns": actual_send_abs_ns - t0_ns,
            "send_deviation_ns": (actual_send_abs_ns - t0_ns) - arrival_ns,
            "event_times_ns": [],
            "outputs": 0,
            "status": None,
            "finish_reason": None,
            "success": False,
            "rejected": False,
            "cancelled": False,
            "timeout": False,
            "error": None,
        }
        try:
            payload = {
                "model": model,
                "prompt": row["prompt_fixture"],
                "max_tokens": row["max_new"],
                "temperature": 0,
                "stream": True,
            }
            async with session.post(url + "/v1/completions", json=payload,
                                    timeout=aiohttp.ClientTimeout(total=request_timeout_s)) as resp:
                record["status"] = resp.status
                record["request_id"] = resp.headers.get("X-Request-ID")
                if resp.status != 200:
                    record["rejected"] = resp.status in (413, 429)
                    try:
                        record["error"] = await resp.json()
                    except Exception:
                        record["error"] = "non-json error"
                    record["completion_ns"] = time.monotonic_ns() - t0_ns
                    return record
                async for raw in resp.content:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except Exception:
                        continue
                    choice = event["choices"][0]
                    if choice.get("finish_reason") is not None:
                        record["finish_reason"] = choice["finish_reason"]
                    elif choice.get("text"):
                        record["event_times_ns"].append(time.monotonic_ns() - t0_ns)
                        record["outputs"] += 1
                record["success"] = record["status"] == 200 and record["finish_reason"] == "length"
                record["completion_ns"] = time.monotonic_ns() - t0_ns
                return record
        except asyncio.TimeoutError:
            record["timeout"] = True
            record["error"] = "timeout"
            record["completion_ns"] = time.monotonic_ns() - t0_ns
            return record
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}"
            record["completion_ns"] = time.monotonic_ns() - t0_ns
            return record
        finally:
            concurrency_state["active"] -= 1


async def run_load(base_url: str, rows: list[dict], *, model: str,
                   max_concurrency: int = 8, request_timeout_s: float = 120.0) -> dict:
    if not base_url.startswith("http://127.0.0.1"):
        raise ValueError("open-loop loadgen only targets 127.0.0.1")
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be > 0")
    t0_ns = time.monotonic_ns()
    sem = asyncio.Semaphore(max_concurrency)
    concurrency_state = {"active": 0, "peak": 0}
    async with aiohttp.ClientSession() as session:
        tasks = [
            _send_one(session, base_url.rstrip("/"), row, t0_ns=t0_ns, sem=sem,
                      request_timeout_s=request_timeout_s,
                      concurrency_state=concurrency_state, model=model)
            for row in rows
        ]
        records = await asyncio.gather(*tasks)
    records = sorted(records, key=lambda r: (r["arrival_ns"], r["rid"]))
    end_ns = max((r.get("completion_ns", 0) for r in records), default=0)
    return {
        "records": records,
        "peak_concurrency": concurrency_state["peak"],
        "max_concurrency_cap": max_concurrency,
        "wall_start_ns": 0,
        "wall_end_ns": end_ns,
        "max_abs_send_deviation_ns": max((abs(r.get("send_deviation_ns", 0)) for r in records),
                                         default=0),
        "open_loop": True,
        "one_token_per_event": True,
        "simulated_backend": True,
    }


def simulated_policy_rounds(rows: list[dict], policies: tuple[str, ...] = ("fifo", "token_budget", "aware"),
                            *, rounds: int = 5) -> list[dict]:
    """Fixed same-trajectory multi-round comparison with rotated policy order (simulated)."""
    from runtime_work.bench.collision import summarize_engine
    from runtime_work.kvguard.engine import Engine
    from runtime_work.kvguard.executor import FakeExecutor
    from runtime_work.kvguard.scheduler import make_planner

    out_rounds = []
    for r in range(rounds):
        order = list(policies[r % len(policies):] + policies[:r % len(policies)])
        # For each round run every policy in the rotated order, preserving the same rows.
        results = {}
        for name in order:
            planner = make_planner(name, max_refresh_inflight=1, max_wait_rounds=6)
            ex = FakeExecutor()
            engine = Engine(ex, scheduler=planner, run_id=f"round{r}_{name}",
                            max_slots=8, max_active_requests=4)
            budget = {"max_actions": 2, "token_budget": 4096, "max_active_requests": 4,
                      "time_unit_ns": 1,
                      "durations": {"PREFILL": 4, "DECODE": 1,
                                    "REFRESH_GROUP": 3, "RELEASE": 1}}
            pending = sorted(rows, key=lambda row: (row["arrival_ns"], row["rid"]))
            idx = 0
            now = 0
            guard = 0
            while idx < len(pending) or engine._has_unfinished():
                if guard > 100000:
                    raise RuntimeError("simulated policy round stalled")
                guard += 1
                while idx < len(pending) and pending[idx]["arrival_ns"] <= now:
                    row = pending[idx]
                    engine.add(row["rid"], prompt_fixture=row["prompt_fixture"],
                               prompt_len=row["prompt_len"], max_new=row["max_new"],
                               arrival_ns=row["arrival_ns"])
                    idx += 1
                result = engine.tick(now_ns=now, budget=budget)
                progressed = any(result[k] for k in ("received", "completed", "cancelled",
                                                     "admitted", "submitted"))
                if not progressed:
                    candidates = []
                    if idx < len(pending):
                        candidates.append(pending[idx]["arrival_ns"])
                    nxt = ex.next_event_time()
                    if nxt is not None:
                        candidates.append(nxt)
                    if not candidates:
                        break
                    now = min(candidates)
            results[name] = summarize_engine(engine, rows)
        out_rounds.append({"round": r, "order": order, "results": results})
    return out_rounds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.workload).read_text().splitlines() if line.strip()]
    result = asyncio.run(run_load(args.url, rows, model=args.model,
                                  max_concurrency=args.max_concurrency))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"requests": len(result["records"]),
                      "peak_concurrency": result["peak_concurrency"],
                      "max_abs_send_deviation_ns": result["max_abs_send_deviation_ns"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
