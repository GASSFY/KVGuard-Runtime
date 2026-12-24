"""T13 CPU tests: engine loop, FakeExecutor ordering/failures, deterministic replay."""
from __future__ import annotations

import json

import pytest

from runtime_work.bench.replay import load_rows, replay_rows, validate_row
from runtime_work.kvguard.engine import Engine, trajectory_token
from runtime_work.kvguard.executor import Action, FakeExecutor
from runtime_work.kvguard.request import CANCELLING, PACKED, RELEASED


def _rows_ab(mode="step"):
    key = "arrival_step" if mode == "step" else "arrival_ns"
    return [
        {"rid": "A", "prompt_fixture": "pa", "prompt_len": 32, "max_new": 3,
         key: 0},
        {"rid": "B", "prompt_fixture": "pb", "prompt_len": 33, "max_new": 2,
         key: 0 if mode == "step" else 10},
    ]


def test_cpu_serial_vs_interleaved_fixed_trajectory_equal(tmp_path):
    rows = _rows_ab("step")
    serial = replay_rows(rows, run_id="serial", budget={"max_actions": 1, "max_active_requests": 1})
    interleaved = replay_rows(rows, run_id="interleaved",
                              budget={"max_actions": 4, "max_active_requests": 4})
    out_s = {r["rid"]: r for r in serial["requests"]}
    out_i = {r["rid"]: r for r in interleaved["requests"]}
    assert out_s["A"]["outputs"] == out_i["A"]["outputs"]
    assert out_s["B"]["outputs"] == out_i["B"]["outputs"]
    assert out_s["A"]["outputs"] == [trajectory_token("A", i) for i in range(3)]
    assert out_s["B"]["outputs"] == [trajectory_token("B", i) for i in range(2)]
    assert out_s["A"]["emitted"] == 3 and out_s["B"]["emitted"] == 2
    assert all(r["phase"] == RELEASED for r in serial["requests"])
    files = replay_rows(rows, run_id="files", output_dir=tmp_path / "run",
                        budget={"max_actions": 4, "max_active_requests": 4})
    assert (tmp_path / "run/plans.jsonl").exists()
    assert (tmp_path / "run/events.jsonl").exists()
    assert (tmp_path / "run/requests.jsonl").exists()
    events = [json.loads(l) for l in (tmp_path / "run/events.jsonl").read_text().splitlines() if l.strip()]
    assert events and all("monotonic_ns" in e for e in events)
    req_rows = [json.loads(l) for l in (tmp_path / "run/requests.jsonl").read_text().splitlines() if l.strip()]
    assert {r["rid"] for r in req_rows} == {"A", "B"}


def test_cpu_out_of_order_completion_does_not_cross_state():
    rows = _rows_ab("step")
    fifo = replay_rows(rows, run_id="fifo", budget={"max_actions": 4, "max_active_requests": 4},
                       completion_order="fifo")
    reverse = replay_rows(rows, run_id="rev", budget={"max_actions": 4, "max_active_requests": 4},
                          completion_order="reverse")
    f = {r["rid"]: r for r in fifo["requests"]}
    r = {r["rid"]: r for r in reverse["requests"]}
    for rid in ("A", "B"):
        assert f[rid]["outputs"] == r[rid]["outputs"]
        assert f[rid]["slot"] == r[rid]["slot"]
        assert f[rid]["generation"] == r[rid]["generation"]
        assert f[rid]["emitted"] == r[rid]["emitted"]
    # Different virtual durations complete B before A when B is faster even if A submitted first.
    durations = {"PREFILL": lambda a: 9 if a.request_id == "A" else 1,
                 "DECODE": lambda a: 9 if a.request_id == "A" else 1,
                 "REFRESH_GROUP": 1, "RELEASE": 1}
    slow_fast = replay_rows(rows, run_id="dyn", budget={"max_actions": 4, "max_active_requests": 4},
                            duration_fn=lambda a: durations[a.kind](a) if callable(durations[a.kind]) else durations[a.kind])
    sf = {r["rid"]: r for r in slow_fast["requests"]}
    for rid in ("A", "B"):
        assert sf[rid]["outputs"] == f[rid]["outputs"]
        assert sf[rid]["phase"] == RELEASED


def test_cpu_cancel_priority_failure_and_stale_generation():
    # Cancel wins over same-round output publication.
    executor = FakeExecutor()
    engine = Engine(executor, run_id="cancel", max_slots=2)
    engine.add("A", prompt_fixture="p", prompt_len=32, max_new=10, arrival_step=0)
    engine.tick(now_ns=0)  # admit + submit PREFILL
    engine.abort("A", "user")  # arrives same round as prefill completion
    result = engine.tick(now_ns=10)  # poll PREFILL completion + process cancel
    assert result["completed"] >= 1 and result["cancelled"] >= 1
    assert engine.requests["A"].phase == CANCELLING
    assert engine.request_outputs("A") == []  # output discarded by cancel priority
    engine.drain()
    assert engine.requests["A"].phase == RELEASED

    # Failure path: action error marks FAILED then releases without publishing tokens.
    def fail_prefill(action):
        return "boom" if action.kind == "PREFILL" else None

    ex2 = FakeExecutor(failure_fn=fail_prefill)
    eng2 = Engine(ex2, run_id="fail", max_slots=1)
    eng2.add("B", prompt_fixture="p", prompt_len=32, max_new=2, arrival_step=0)
    eng2.drain()
    req = eng2.requests["B"]
    assert req.phase == RELEASED and req.final_reason == "boom"
    assert eng2.request_outputs("B") == []

    # Duplicate completion for same ticket is never committed twice.
    ex3 = FakeExecutor()
    eng3 = Engine(ex3, run_id="dup", max_slots=1)
    eng3.add("C", prompt_fixture="p", prompt_len=32, max_new=2, arrival_step=0)
    eng3.tick(now_ns=0)
    events = ex3.poll(100)
    assert len(events) == 1
    assert eng3._commit(events[0]) is True
    assert eng3._commit(events[0]) is False
    assert eng3.duplicate_commits == 1

    # Stale generation event is dropped before commit.
    ex4 = FakeExecutor()
    eng4 = Engine(ex4, run_id="stale", max_slots=1)
    eng4.add("D", prompt_fixture="p", prompt_len=32, max_new=1, arrival_step=0)
    eng4.tick(now_ns=0)
    ev = ex4.poll(100)[0]
    stale = Action("DECODE", "D", 999, 0, 1)
    from runtime_work.kvguard.executor import CompletionEvent
    stale_event = CompletionEvent(ev.ticket + 100, stale, 1, True, True, None)
    assert eng4._commit(stale_event) is False
    assert eng4.stale_events == 1
    assert eng4.request_outputs("D") == []


def test_cpu_refresh_boundary_force_length_and_idle_wait():
    # P=32 max_new=500 crosses boundary at W=512 after 513 outputs, then refreshes and continues.
    ex = FakeExecutor()
    eng = Engine(ex, run_id="boundary", max_slots=1)
    eng.add("R", prompt_fixture="p", prompt_len=32, max_new=600, arrival_step=0)
    eng.drain(budget={"max_actions": 1, "decode_bytes": 100})
    req = eng.requests["R"]
    phases = [e.phase for e in eng._trace.events]
    assert req.phase == RELEASED
    assert req.emitted == 600 and req.W == 599
    assert "pack_group" in phases
    assert eng.plans and any(a["kind"] == "REFRESH_GROUP"
                             for p in eng.plans for a in p["actions"])
    assert eng.stale_events == 0

    # Empty queue waits for events by jumping time, not busy-looping rounds.
    ex2 = FakeExecutor(duration_fn=lambda a: 50)
    eng2 = Engine(ex2, run_id="idle", max_slots=1)
    eng2.add("I", prompt_fixture="p", prompt_len=32, max_new=2, arrival_step=0)
    info = eng2.drain(budget={"max_actions": 1})
    assert info["idle_jumps"] > 0
    assert info["rounds"] < 30
    assert eng2.requests["I"].phase == RELEASED

    # Mixed step / wall-clock rows rejected.
    with pytest.raises(ValueError):
        load_rows_from_dicts([
            {"rid": "a", "prompt_fixture": "p", "prompt_len": 32, "max_new": 1, "arrival_step": 0},
            {"rid": "b", "prompt_fixture": "p", "prompt_len": 32, "max_new": 1, "arrival_ns": 5},
        ])


def load_rows_from_dicts(rows):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "rows.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return load_rows(p)


def test_cpu_row_validation():
    good = _rows_ab("step")[0]
    assert validate_row(good) is good
    with pytest.raises(ValueError):
        validate_row({k: v for k, v in good.items() if k != "rid"})
    with pytest.raises(ValueError):
        validate_row({**good, "prompt_len": 31})
    with pytest.raises(ValueError):
        validate_row({**good, "max_new": 0})
    with pytest.raises(ValueError):
        validate_row({**good, "arrival_ns": 5})  # both step and ns
    with pytest.raises(ValueError):
        validate_row({k: v for k, v in good.items() if k != "arrival_step"})
