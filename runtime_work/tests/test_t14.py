"""T14 CPU tests: admission safety, three schedulers and A/B/C/D/E collision scenarios."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from runtime_work.bench.collision import (
    run_ab_scenario,
    run_abc_scenario,
    run_combined_scenario,
    run_de_scenario,
)
from runtime_work.kvguard.admission import (
    BudgetError,
    MemoryAdmission,
    PoolBudget,
    RequestDemand,
)
from runtime_work.kvguard.scheduler import (
    AwarePlanner,
    FIFOPlanner,
    TokenBudgetPlanner,
)


def _snapshot(entries, now=10):
    reqs = {}
    for e in entries:
        rid = e["rid"]
        req = SimpleNamespace(
            generation=e.get("generation", 1),
            arrival_ns=e.get("arrival", 0),
            last_progress_ns=e.get("last_progress"),
        )
        reqs[rid] = {
            "request": req,
            "phase": e["phase"],
            "P": e.get("P", 160),
            "W": e.get("W", 0),
            "L": e.get("P", 160) + e.get("W", 0),
            "emitted": e.get("emitted", 1),
            "max_new": e.get("max_new", 100),
            "boundary": e.get("boundary", 544),
            "slot": e.get("slot", 0),
            "generation": e.get("generation", 1),
            "arrival_ns": e.get("arrival", 0),
            "last_progress_ns": e.get("last_progress", e.get("arrival", 0)),
            "in_flight": e.get("in_flight", False),
            "inflight_kind": e.get("inflight_kind"),
            "cancelled": False,
            "refresh_groups_done": 0,
            "refresh_groups_total": 1,
        }
    return {"now_ns": now, "requests": reqs, "free_slots": 4, "slots": 4}


def test_cpu_pool_budget_transitions_and_admission():
    pool = PoolBudget("v", 100)
    assert pool.free_now == 100
    pool.reserve(30)
    assert pool.free_now == 70 and pool.reserved == 30
    pool.submit(30)
    assert pool.inflight == 30 and pool.reserved == 0 and pool.free_now == 70
    pool.complete(30, retire=True)
    assert pool.active == 0 and pool.retiring == 30
    pool.finish_retire(20)
    assert pool.retiring == 10
    pool.check_invariants()
    with pytest.raises(BudgetError):
        pool.reserve(1000)
    with pytest.raises(BudgetError):
        pool.complete(100)

    pools = {"vc": PoolBudget("vc", 60), "kc": PoolBudget("kc", 100)}
    adm = MemoryAdmission(pools, workspace_total=50, max_wait_rounds=2)
    assert adm.empty_system_can_serve(RequestDemand({"vc": 50}, 20))
    assert not adm.empty_system_can_serve(RequestDemand({"vc": 70}, 20))
    assert not adm.empty_system_can_serve(RequestDemand({"vc": 10}, 60))
    assert adm.admit_request("r_big", RequestDemand({"vc": 70}, 0)) == (False, "too_large")
    assert adm.admit_request("r1", RequestDemand({"vc": 50}, 20)) == (True, "admitted")
    assert pools["vc"].reserved == 50 and adm.workspace_used == 20
    assert adm.admit_request("r2", RequestDemand({"vc": 20}, 0)) == (False, "wait")
    assert adm.admit_request("r2", RequestDemand({"vc": 20}, 0)) == (False, "wait")
    assert adm.admit_request("r2", RequestDemand({"vc": 20}, 0)) == (False, "rejected_wait_timeout")
    adm.commit_admitted("r1", RequestDemand({"vc": 50}, 20))
    assert pools["vc"].inflight == 50 and adm.workspace_used == 0
    adm.release_admitted("r1", RequestDemand({"vc": 50}, 20))
    assert pools["vc"].active == 50
    adm.invariants()


def test_cpu_refresh_path_does_not_credit_cross_pool():
    pools = {
        "bf16_staging": PoolBudget("bf16_staging", 100, active=60),
        "k_compressed": PoolBudget("k_compressed", 100),
        "workspace": PoolBudget("workspace", 50),
    }
    adm = MemoryAdmission(pools, workspace_total=50)
    res = adm.simulate_refresh_path(
        RequestDemand({"k_compressed": 70}, workspace_bytes=10),
        source_pool="bf16_staging", source_releasable=60,
    )
    assert res["ok"] is True
    assert res["before"] == {"bf16_staging": 40, "k_compressed": 100, "workspace": 50}
    assert res["after"]["bf16_staging"] == 100  # freed source returns to its own pool
    assert res["after"]["k_compressed"] == 30   # NOT credited with bf16 bytes
    assert res["after_workspace"] == 40
    assert "return_source_to_own_pool" in res["steps"]
    bad = adm.simulate_refresh_path(
        RequestDemand({"k_compressed": 190}),
        source_pool="bf16_staging", source_releasable=60,
    )
    assert bad["ok"] is False and "k_compressed" in bad["reason"]
    bad_ws = adm.simulate_refresh_path(
        RequestDemand({"k_compressed": 10}, workspace_bytes=60),
        source_pool="bf16_staging", source_releasable=60,
    )
    assert bad_ws["ok"] is False and "workspace" in bad_ws["reason"]


def test_cpu_fifo_token_budget_and_aware_priorities():
    snap = _snapshot([
        {"rid": "A", "phase": "CALIBRATING", "arrival": 0, "P": 2080},
        {"rid": "B", "phase": "PREFILLING", "arrival": 1, "P": 2207},
    ])
    fifo = FIFOPlanner()
    plan = fifo.plan(snap, {"max_actions": 1})
    assert [a.request_id for a in plan.actions] == ["A"]
    assert any(d["rid"] == "B" and not d["selected"] and d["reason"] == "max_actions"
               and "A:DECODE" in d["candidates"] for d in fifo.last_decisions)

    snap_tb = _snapshot([
        {"rid": "P1", "phase": "PREFILLING", "arrival": 0, "P": 100},
        {"rid": "P2", "phase": "PREFILLING", "arrival": 1, "P": 100},
    ])
    tb = TokenBudgetPlanner(token_budget=150)
    p1 = tb.plan(snap_tb, {"max_actions": 2, "token_budget": 150})
    assert [a.request_id for a in p1.actions] == ["P1"]
    assert any(d["rid"] == "P2" and d["reason"] == "token_budget" for d in tb.last_decisions)
    p2 = tb.plan(snap_tb, {"max_actions": 2, "token_budget": 150})
    assert [a.request_id for a in p2.actions] == ["P2"]

    snap_aw = _snapshot([
        {"rid": "UrgentDecode", "phase": "CALIBRATING", "arrival": 0, "last_progress": 5},
        {"rid": "Refresh", "phase": "REFRESH_READY", "arrival": 1, "W": 512,
         "last_progress": 9},
        {"rid": "Prefill", "phase": "PREFILLING", "arrival": 2, "P": 160,
         "last_progress": 9},
    ], now=10)
    aware = AwarePlanner(max_wait_rounds=8)
    p = aware.plan(snap_aw, {"max_actions": 1, "timeout_rounds": 6})
    assert [a.request_id for a in p.actions] == ["UrgentDecode"]
    p = aware.plan(snap_aw, {"max_actions": 2, "timeout_rounds": 6})
    assert [a.request_id for a in p.actions] == ["UrgentDecode", "Refresh"]
    # max_refresh_inflight=1 blocks a second refresh; feasible prefill is still selected.
    snap_r = _snapshot([
        {"rid": "InflightRefresh", "phase": "REFRESHING", "arrival": 0, "in_flight": True,
         "inflight_kind": "REFRESH_GROUP"},
        {"rid": "Refresh2", "phase": "REFRESH_READY", "arrival": 1, "W": 512,
         "last_progress": 9},
        {"rid": "Prefill", "phase": "PREFILLING", "arrival": 2, "P": 160,
         "last_progress": 9},
    ], now=10)
    p = aware.plan(snap_r, {"max_actions": 2, "timeout_rounds": 6})
    assert any(a.request_id == "Prefill" for a in p.actions)
    assert any(d["rid"] == "Refresh2" and d["reason"] == "max_refresh_inflight"
               for d in aware.last_decisions)
    # Aged prefill is boosted above normal refresh/decode.
    snap_age = _snapshot([
        {"rid": "OldPrefill", "phase": "PREFILLING", "arrival": 0, "last_progress": 0, "P": 160},
        {"rid": "Refresh", "phase": "REFRESH_READY", "arrival": 1, "W": 512,
         "last_progress": 9},
    ], now=10)
    p = aware.plan(snap_age, {"max_actions": 1, "time_unit_ns": 1})
    assert [a.request_id for a in p.actions] == ["OldPrefill"]
    # Memory safety skips infeasible candidate but continues to others.
    p = aware.plan(snap_age, {"max_actions": 2, "memory_free": {"global": 0},
                              "refresh_group_bytes": 100, "prefill_token_bytes": 1})
    assert p.actions == []
    assert all(d["reason"].startswith("memory_insufficient") or d["reason"] == "max_actions"
               for d in aware.last_decisions)


def test_cpu_scenario_de_and_ab_collision():
    de = run_de_scenario()
    assert de["blocked_before_event"] is True
    assert de["new_generation"] == 2  # D allocated generation 1, E reuses at generation 2
    assert de["stale_callbacks"] == 1 and de["payload_preserved"] is True
    ab = run_ab_scenario()
    assert ab["simulated"] is True
    assert ab["ab_ready"]["A"]["W"] == 512 and ab["ab_ready"]["B"]["W"] == 385
    assert ab["ab_ready"]["A"]["L"] == 2592 and ab["ab_ready"]["B"]["L"] == 2592
    assert ab["A"]["emitted"] == 769 and ab["B"]["emitted"] == 769
    assert ab["max_refresh_per_round"] <= 1


def test_cpu_scenario_abc_and_combined_policies():
    abc = run_abc_scenario()
    assert abc["C"]["emitted"] == 32
    assert abc["A_last_emitted"] == 769 and abc["B_last_emitted"] == 769
    combined = run_combined_scenario()
    assert set(combined) == {"fifo", "token_budget", "aware"}
    for name, result in combined.items():
        assert result["simulated"] is True
        assert len(result["requests"]) == 4
        assert all(r["phase"] == "RELEASED" for r in result["requests"])
        metrics = result["metrics"]
        assert metrics["simulated"] is True
        assert metrics["total_output_tokens"] > 0
        for key in ("peak_round_bytes", "max_wait_ns", "p99_itl_ns", "short_ttft_ns",
                    "long_completion_ns", "failures", "goodput_req_per_s"):
            assert key in metrics
