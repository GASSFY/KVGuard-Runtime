"""T14 collision scenarios and scheduler metric summaries (simulated)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from runtime_work.kvguard.admission import MemoryAdmission, PoolBudget, RequestDemand
from runtime_work.kvguard.engine import Engine, trajectory_token
from runtime_work.kvguard.executor import FakeExecutor
from runtime_work.kvguard.memory.pool import BlockPool
from runtime_work.kvguard.memory.retire import RetireQueue
from runtime_work.kvguard.scheduler import (
    AwarePlanner,
    FIFOPlanner,
    TokenBudgetPlanner,
    make_planner,
)
from runtime_work.kvguard.request import (
    PACKED,
    RELEASED,
    REFRESH_READY,
    REFRESHING,
)


class LockstepPlanner(AwarePlanner):
    """Scenario planner: hold A while B prefills, then batch A/B decode in lockstep."""

    def plan(self, snapshot, budget):
        from runtime_work.kvguard.scheduler import Plan
        reqs = snapshot["requests"]
        b = reqs.get("B")
        # Hold A completely while B prefill is pending or in flight.
        if b is not None and (b["phase"] == "PREFILLING"
                              or b.get("inflight_kind") == "PREFILL"):
            candidates = self._candidates(snapshot, budget)
            selected = [c for c in candidates if c["rid"] == "B" and c["kind"] == "PREFILL"]
            self.last_decisions = [{"rid": "B", "kind": "PREFILL", "selected": bool(selected),
                                    "reason": "lockstep: finish B prefill first"}]
            return Plan(actions=[c["action"] for c in selected], decisions=self.last_decisions)
        eligible = []
        for rid, info in sorted(reqs.items()):
            if info.get("in_flight"):
                continue
            if info["phase"] in ("CALIBRATING", PACKED) and info["emitted"] < info["max_new"]:
                eligible.append(rid)
        if "A" in reqs and "B" in reqs and len(eligible) == 2 and "A" in eligible and "B" in eligible:
            candidates = self._candidates(snapshot, budget)
            chosen = [c for c in candidates if c["rid"] in eligible and c["kind"] == "DECODE"]
            if len(chosen) == 2:
                self.last_decisions = [{"rid": c["rid"], "kind": "DECODE", "selected": True,
                                        "reason": "lockstep pair"} for c in chosen]
                return Plan(actions=[c["action"] for c in chosen], decisions=self.last_decisions)
        return super().plan(snapshot, budget)


def _advance(engine, executor, budget, now, history, until=None, max_ticks=20000):
    ticks = 0
    while ticks < max_ticks:
        if until is not None and until(engine):
            return now
        ticks += 1
        result = engine.tick(now_ns=now, budget=budget)
        history.append(_snapshot_states(engine))
        progressed = any(result[k] for k in ("completed", "cancelled", "admitted", "submitted"))
        if not progressed:
            nxt = executor.next_event_time()
            if nxt is not None and nxt > now:
                now = nxt
                continue
            if nxt is None:
                return now
            return now
    raise RuntimeError("advance exceeded max ticks")


def _snapshot_states(engine) -> dict:
    out = {"now_ns": engine._now_ns}
    for rid, req in engine.requests.items():
        out[rid] = {
            "phase": req.phase, "W": req.W, "L": req.L, "emitted": req.emitted,
            "P": req.P, "max_new": req.max_new, "boundary": req.boundary,
            "slot": req.slot, "generation": req.generation,
        }
    return out


def run_ab_scenario():
    executor = FakeExecutor()
    planner = LockstepPlanner(max_refresh_inflight=1)
    engine = Engine(executor, scheduler=planner, run_id="scenario_ab", max_slots=4)
    engine.add("A", prompt_fixture="pa", prompt_len=2080, max_new=769, arrival_step=0)
    history = []
    budget = {"max_actions": 2, "durations": {"PREFILL": 4, "DECODE": 1,
              "REFRESH_GROUP": 3, "RELEASE": 1}}
    now = 0
    # Run A until W=126 and its next DECODE is in flight.
    now = _advance(
        engine, executor, budget, now, history,
        until=lambda e: ("A" in e.requests and e.requests["A"].W == 126
                         and "A" in e._in_flight
                         and e._in_flight["A"]["action"].kind == "DECODE"),
    )
    engine.add("B", prompt_fixture="pb", prompt_len=2207, max_new=769, arrival_step=now)
    ab_ready_tick = None
    # Capture both-ready moment during lockstep.
    for _ in range(20000):
        if (all(rid in engine.requests for rid in ("A", "B"))
                and engine.requests["A"].phase in (REFRESH_READY, REFRESHING, PACKED)
                and engine.requests["B"].phase in (REFRESH_READY, REFRESHING, PACKED)
                and engine.requests["A"].W == 512 and engine.requests["B"].W == 385):
            ab_ready_tick = _snapshot_states(engine)
            break
        if not engine._has_unfinished():
            break
        result = engine.tick(now_ns=now, budget=budget)
        history.append(_snapshot_states(engine))
        if not any(result[k] for k in ("completed", "cancelled", "admitted", "submitted")):
            nxt = executor.next_event_time()
            if nxt is not None and nxt > now:
                now = nxt
            elif nxt is None:
                break
    assert ab_ready_tick is not None, "A and B never reached boundary together"
    # Continue to finish both (M=769); track C injection later in combined scenario.
    engine.drain(budget=budget)
    a, b = engine.requests["A"], engine.requests["B"]
    assert a.phase == RELEASED and b.phase == RELEASED
    assert a.emitted == 769 and b.emitted == 769
    # Refresh max in-flight must never exceed 1 (check plans).
    max_refresh = 0
    for plan in engine.plans:
        round_refresh = sum(1 for a in plan["actions"] if a["kind"] == "REFRESH_GROUP")
        max_refresh = max(max_refresh, round_refresh)
    assert max_refresh <= 1
    return {
        "simulated": True,
        "ab_ready": ab_ready_tick,
        "A": {"W": a.W, "L": a.L, "emitted": a.emitted, "phase": a.phase},
        "B": {"W": b.W, "L": b.L, "emitted": b.emitted, "phase": b.phase},
        "history_ticks": len(history),
        "max_refresh_per_round": max_refresh,
    }


def run_abc_scenario():
    executor = FakeExecutor()
    planner = LockstepPlanner(max_refresh_inflight=1)
    engine = Engine(executor, scheduler=planner, run_id="scenario_abc", max_slots=4)
    engine.add("A", prompt_fixture="pa", prompt_len=2080, max_new=769, arrival_step=0)
    budget = {"max_actions": 2, "durations": {"PREFILL": 4, "DECODE": 1,
              "REFRESH_GROUP": 3, "RELEASE": 1}}
    now = 0
    history = []
    now = _advance(engine, executor, budget, now, history,
                   until=lambda e: ("A" in e.requests and e.requests["A"].W == 126
                                    and "A" in e._in_flight))
    engine.add("B", prompt_fixture="pb", prompt_len=2207, max_new=769, arrival_step=now)
    while not (engine.requests["A"].phase in (REFRESH_READY, REFRESHING, PACKED)
               and engine.requests["B"].phase in (REFRESH_READY, REFRESHING, PACKED)
               and engine.requests["A"].W == 512 and engine.requests["B"].W == 385):
        result = engine.tick(now_ns=now, budget=budget)
        if not any(result[k] for k in ("completed", "cancelled", "admitted", "submitted")):
            nxt = executor.next_event_time()
            assert nxt is not None and nxt >= now
            now = nxt
    c_arrival = now
    engine.add("C", prompt_fixture="pc", prompt_len=160, max_new=32, arrival_step=now)
    # Run until C emits first token and all finish.
    c_first_token_ns = None
    max_long_wait = 0
    for _ in range(20000):
        result = engine.tick(now_ns=now, budget=budget)
        c = engine.requests["C"]
        if c_first_token_ns is None and c.emitted >= 1:
            c_first_token_ns = now
        if not any(result[k] for k in ("completed", "cancelled", "admitted", "submitted")):
            nxt = executor.next_event_time()
            if nxt is not None and nxt > now:
                now = nxt
            elif not engine._has_unfinished():
                break
    assert all(engine.requests[r].phase == RELEASED for r in ("A", "B", "C"))
    c = engine.requests["C"]
    assert len(engine.request_outputs("C")) == 32
    assert c_first_token_ns is not None
    assert len(engine.request_outputs("A")) == 769
    assert len(engine.request_outputs("B")) == 769
    return {
        "simulated": True,
        "C": {"arrival_ns": c_arrival, "first_token_ns": c_first_token_ns,
              "wait_ns": (c_first_token_ns or 0) - c_arrival,
              "emitted": c.emitted, "phase": c.phase},
        "A_last_emitted": engine.requests["A"].emitted,
        "B_last_emitted": engine.requests["B"].emitted,
    }


def run_de_scenario():
    pool = BlockPool(1)
    retire = RetireQueue(pool)

    class Ev:
        def __init__(self):
            self.done = False

        def complete(self):
            self.done = True

        def query(self):
            return self.done

    d = pool.allocate_many(1, owner="D")[0]
    pool.set_payload(d, "D-group-target")
    ev_d = Ev()
    pool.cancel_writing(d)
    retire.defer(d, [ev_d])
    e_blocked = False
    try:
        pool.allocate_many(1, owner="E")
    except Exception:
        e_blocked = True
    assert e_blocked
    ev_d.complete()
    assert retire.poll() == 1
    e = pool.allocate_many(1, owner="E")[0]
    pool.set_payload(e, "E-new-group")
    assert e.id == d.id and e.generation == d.generation + 1
    before = (pool.slot_state(e).refcount, set(pool.slot_state(e).owners), pool.get_payload(e))
    stale = retire.deliver_event(d, ev_d)
    after = (pool.slot_state(e).refcount, set(pool.slot_state(e).owners), pool.get_payload(e))
    assert stale is False and before == after == (1, {"E"}, "E-new-group")
    return {"simulated": True, "blocked_before_event": e_blocked,
            "reused_id": e.id, "new_generation": e.generation,
            "stale_callbacks": retire.stale_callbacks, "payload_preserved": True}


def run_combined_scenario():
    rows = [
        {"rid": "L1", "prompt_fixture": "long1", "prompt_len": 2207, "max_new": 420,
         "arrival_step": 0},
        {"rid": "S1", "prompt_fixture": "short", "prompt_len": 160, "max_new": 12,
         "arrival_step": 0},
        {"rid": "L2", "prompt_fixture": "long2", "prompt_len": 2080, "max_new": 120,
         "arrival_step": 3, "cancel_trigger": 5},
        {"rid": "E1", "prompt_fixture": "early", "prompt_len": 160, "max_new": 3,
         "arrival_step": 50},
    ]
    results = {}
    for name in ("fifo", "token_budget", "aware"):
        planner = make_planner(name, max_refresh_inflight=1, max_wait_rounds=6)
        ex = FakeExecutor()
        engine = Engine(ex, scheduler=planner, run_id=f"combined_{name}",
                        max_slots=4, max_active_requests=2)
        budget = {"max_actions": 2, "token_budget": 3000, "time_unit_ns": 1,
                  "max_active_requests": 2,
                  "durations": {"PREFILL": 4, "DECODE": 1,
                                "REFRESH_GROUP": 3, "RELEASE": 1}}
        pending = sorted(rows, key=lambda r: (r["arrival_step"], r["rid"]))
        idx = 0
        now = 0
        rounds = 0
        seen_phases = set()
        while idx < len(pending) or engine._has_unfinished():
            if rounds > 50000:
                raise RuntimeError("combined deadlock")
            while idx < len(pending) and pending[idx]["arrival_step"] <= now:
                row = pending[idx]
                engine.add(row["rid"], prompt_fixture=row["prompt_fixture"],
                           prompt_len=row["prompt_len"], max_new=row["max_new"],
                           arrival_step=row["arrival_step"],
                           force_length=row.get("force_length"),
                           cancel_trigger=row.get("cancel_trigger"))
                idx += 1
            result = engine.tick(now_ns=now, budget=budget)
            rounds += 1
            for req in engine.requests.values():
                seen_phases.add(req.phase)
                if req.phase == REFRESH_READY:
                    assert req.L == req.boundary
            progressed = any(result[k] for k in ("received", "completed", "cancelled",
                                                 "admitted", "submitted"))
            if not progressed:
                candidates = []
                if idx < len(pending):
                    candidates.append(pending[idx]["arrival_step"])
                nxt = ex.next_event_time()
                if nxt is not None:
                    candidates.append(nxt)
                if not candidates:
                    break
                chosen = min(candidates)
                if chosen <= now and not progressed:
                    now += 1
                else:
                    now = chosen
        # Repeated cancel idempotence on L2.
        if "L2" in engine.requests:
            req = engine.requests["L2"]
            req.cancel("repeat-cancel")
            assert req.phase in (RELEASED, "CANCELLING")
        summary = engine.summary()
        released = [r for r in summary["requests"] if r["phase"] == RELEASED]
        assert len(released) == len(summary["requests"]) == 4
        for row in rows:
            rid = row["rid"]
            req = engine.requests[rid]
            expected_max = row.get("force_length") or row["max_new"]
            if req.cancelled:
                assert req.emitted < expected_max or req.final_reason in ("max_new", "cancel_trigger")
            else:
                assert req.emitted == expected_max, (name, rid, req.emitted, expected_max)
            outputs = engine.request_outputs(rid)
            assert len(outputs) == req.emitted
            assert outputs == [trajectory_token(rid, i) for i in range(req.emitted)]
        metrics = summarize_engine(engine, rows)
        results[name] = {
            "simulated": True,
            "requests": [{k: r[k] for k in ("rid", "phase", "emitted", "W", "final_reason",
                                            "generation", "slot")}
                         for r in summary["requests"]],
            "metrics": metrics,
            "rounds": rounds,
            "seen_phases": sorted(seen_phases),
        }
    return results


def summarize_engine(engine, rows, *, short_limit=512, ttft_slo_ns=20, tpot_slo_ns=5) -> dict:
    """Synthetic SLOs in virtual nanoseconds. Wait means arrival to first dispatch."""
    waits = []
    unfinished = 0
    dispatched = {e.request: e.monotonic_ns for e in engine._trace.events
                  if e.phase == "prefill"}
    trace = engine._trace.events
    commits = {}
    for event in trace:
        if event.phase == "commit" and event.action_kind in ("PREFILL", "DECODE"):
            commits.setdefault(event.request, []).append(event.monotonic_ns)
    total_tokens = 0
    good = 0
    itls = []
    ttft = []
    completion = []
    failures = 0
    arrivals = {row["rid"]: row.get("arrival_step", row.get("arrival_ns", 0)) for row in rows}
    for rid, req in engine.requests.items():
        times = sorted(commits.get(rid, []))
        outputs = engine.request_outputs(rid)
        total_tokens += len(outputs)
        if len(times) >= 2:
            itls.extend(times[i + 1] - times[i] for i in range(len(times) - 1))
        if rid in dispatched:
            waits.append(dispatched[rid] - arrivals[rid])
        if req.phase != RELEASED:
            unfinished += 1
        if req.final_reason != "max_new" or req.cancelled or req.phase != RELEASED or not times:
            failures += 1
            continue
        first = times[0] - arrivals[rid]
        if req.P <= short_limit:
            ttft.append(first)
        else:
            completion.append(times[-1] - arrivals[rid])
        good += int(first <= ttft_slo_ns and
                    times[-1] - times[0] <= tpot_slo_ns * (len(times) - 1))
    peak_round_bytes = 0
    for plan in engine.plans:
        total = sum(a["estimated_new_bytes"] for a in plan["actions"])
        peak_round_bytes = max(peak_round_bytes, total)
    itls_sorted = sorted(itls)
    if len(itls_sorted) >= 100:
        idx = max(0, math.ceil(0.99 * len(itls_sorted)) - 1)
        p99 = itls_sorted[idx]
    else:
        p99 = "insufficient(<100 samples)"
    missing = len(set(arrivals) - set(engine.requests))
    duration_s = (engine._now_ns - min(arrivals.values(), default=0)) / 1e9
    return {
        "simulated": True,
        "peak_round_bytes": peak_round_bytes,
        "max_wait_ns": max(waits, default=None),
        "slo_ns": {"ttft": ttft_slo_ns, "tpot": tpot_slo_ns},
        "short_prompt_limit": short_limit,
        "unfinished": unfinished + missing,
        "p99_itl_ns": p99,
        "itl_samples": len(itls_sorted),
        "short_ttft_ns": max(ttft, default=None),
        "long_completion_ns": max(completion, default=None),
        "failures": failures + missing,
        "goodput_req_per_s": good / duration_s if duration_s > 0 else 0,
        "total_output_tokens": total_tokens,
    }


def run_all():
    return {
        "ab": run_ab_scenario(),
        "abc": run_abc_scenario(),
        "de": run_de_scenario(),
        "combined": run_combined_scenario(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = run_all()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "ab_ticks": result["ab"]["history_ticks"],
                      "combined_policies": sorted(result["combined"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
