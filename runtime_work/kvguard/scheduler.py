"""T14 FIFO, TokenBudget and Aware schedulers sharing safety and refresh limits."""
from __future__ import annotations

from dataclasses import dataclass

from runtime_work.kvguard.admission import MemoryAdmission, RequestDemand, BudgetError
from runtime_work.kvguard.executor import Action

PHASE_TO_KIND = {
    "PREFILLING": "PREFILL",
    "CALIBRATING": "DECODE",
    "PACKED": "DECODE",
    "REFRESH_READY": "REFRESH_GROUP",
    "REFRESHING": "REFRESH_GROUP",
    "FINISHING": "RELEASE",
    "CANCELLING": "RELEASE",
    "FAILED": "RELEASE",
}


@dataclass
class Plan:
    actions: list
    decisions: list
    submit_mode: str = "batch"


class BasePlanner:
    def __init__(self, *, admission: MemoryAdmission | None = None,
                 max_refresh_inflight: int = 1, max_wait_rounds: int = 8,
                 token_budget: int = 4096, submit_mode: str = "batch", costs=None):
        self.costs = costs
        self.admission = admission
        self.max_refresh_inflight = int(max_refresh_inflight)
        self.max_wait_rounds = int(max_wait_rounds)
        self.token_budget = int(token_budget)
        self.submit_mode = submit_mode
        self.last_decisions: list[dict] = []
        self._round = 0

    # ---- shared candidate construction / safety ----
    def _candidates(self, snapshot: dict, budget: dict) -> list[dict]:
        durations = budget.get("durations", {"PREFILL": 4, "DECODE": 1,
                                             "REFRESH_GROUP": 3, "RELEASE": 1})
        candidates = []
        for rid, info in sorted(snapshot["requests"].items()):
            if info.get("in_flight"):
                continue
            phase = info["phase"]
            kind = PHASE_TO_KIND.get(phase)
            if kind is None:
                continue
            if kind == "DECODE" and info["emitted"] >= info["max_new"]:
                continue
            if info.get("cancelled") and kind != "RELEASE":
                continue
            if kind == "REFRESH_GROUP":
                payload = {"group": info.get("refresh_groups_done", 0),
                           "groups": info.get("refresh_groups_total", 1)}
                est = budget.get("refresh_group_bytes", 32 * 8 * 512 * 4 * 2)
            elif kind == "PREFILL":
                payload = {}
                est = info["P"] * budget.get("prefill_token_bytes", 0)
            elif kind == "DECODE":
                payload = {}
                est = budget.get("decode_bytes", 32 * 8 * 128 * 2 * 3)
            else:
                payload = {}
                est = 0
            req = info["request"]
            duration = int(durations.get(kind, 1))
            if self.costs is not None:
                duration = self.costs.predict(kind, req, duration)
            candidates.append({
                "rid": rid,
                "kind": kind,
                "action": Action(
                    kind=kind,
                    request_id=rid,
                    generation=req.generation,
                    estimated_new_bytes=int(est),
                    estimated_duration_ns=duration,
                    payload=payload,
                ),
                "arrival_ns": info.get("arrival_ns", req.arrival_ns),
                "last_progress_ns": info.get("last_progress_ns", req.last_progress_ns or 0),
                "now_ns": snapshot.get("now_ns", 0),
                "P": info["P"],
                "emitted": info["emitted"],
                "phase": phase,
            })
        return candidates

    def _inflight_refresh(self, snapshot: dict) -> int:
        count = 0
        for info in snapshot["requests"].values():
            if info.get("in_flight") and info.get("inflight_kind") == "REFRESH_GROUP":
                count += 1
        return count

    def _memory_ok(self, candidate: dict, booked: dict) -> tuple[bool, str]:
        free = booked.get("free")
        if free is None:
            return True, "ok"
        # Optional coarse per-kind memory budget in bytes for stress simulations.
        need = candidate["action"].estimated_new_bytes
        pool = booked.get("kind_pool", {}).get(candidate["kind"], "global")
        if free.get(pool, 0) < need:
            return False, f"memory_insufficient:{pool}"
        free[pool] -= need
        return True, "ok"

    def _select(self, ordered: list[dict], snapshot: dict, budget: dict,
                token_costs: dict[str, int] | None = None) -> Plan:
        max_actions = int(budget.get("max_actions", 4))
        budget_view = dict(budget)
        if "memory_free" in budget:
            budget_view["free"] = dict(budget["memory_free"])
        refresh_limit = min(self.max_refresh_inflight,
                            int(budget.get("max_refresh_inflight", self.max_refresh_inflight)))
        rotation = int(budget.get("refresh_rotation_offset", 0))
        refresh_inflight = self._inflight_refresh(snapshot)
        selected: list[Action] = []
        selected_rids: set[str] = set()
        decisions = []
        remaining_tokens = int(budget.get("token_budget", self.token_budget))
        candidate_labels = [f"{c['rid']}:{c['kind']}" for c in ordered]
        refresh_candidates = [c for c in ordered if c["kind"] == "REFRESH_GROUP"]
        for idx, cand in enumerate(ordered):
            rid, kind = cand["rid"], cand["kind"]
            reason = None
            if rid in selected_rids:
                reason = "one_action_per_request"
            elif len(selected) >= max_actions:
                reason = "max_actions"
            elif kind == "REFRESH_GROUP" and refresh_inflight >= refresh_limit:
                reason = "max_refresh_inflight"
            else:
                if token_costs is not None:
                    cost = token_costs.get(kind, 0)
                    if cost > remaining_tokens:
                        reason = "token_budget"
                if reason is None:
                    ok, why = self._memory_ok(cand, budget_view)
                    if not ok:
                        reason = why
            if reason is not None:
                decisions.append({
                    "rid": rid, "kind": kind, "selected": False, "reason": reason,
                    "candidates": candidate_labels,
                    "refresh_candidates": [f"{c['rid']}:{c['kind']}" for c in refresh_candidates],
                })
                continue
            if token_costs is not None:
                remaining_tokens -= token_costs.get(kind, 0)
            selected.append(cand["action"])
            selected_rids.add(rid)
            if kind == "REFRESH_GROUP":
                refresh_inflight += 1
            decisions.append({
                "rid": rid, "kind": kind, "selected": True, "reason": "selected",
                "candidates": candidate_labels,
            })
        self.last_decisions = decisions
        return Plan(actions=selected, decisions=decisions, submit_mode=self.submit_mode)

    def plan(self, snapshot: dict, budget: dict) -> Plan:
        raise NotImplementedError


class FIFOPlanner(BasePlanner):
    def plan(self, snapshot: dict, budget: dict) -> Plan:
        candidates = self._candidates(snapshot, budget)
        candidates.sort(key=lambda c: (c["arrival_ns"], c["rid"]))
        return self._select(candidates, snapshot, budget)


class TokenBudgetPlanner(BasePlanner):
    def admission_error(self, request, budget):
        # Prefill is atomic until the executor supports real chunking.
        if request.P > int(budget.get("token_budget", self.token_budget)):
            return "prefill_exceeds_token_budget"
        return None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._cursor = 0

    def plan(self, snapshot: dict, budget: dict) -> Plan:
        candidates = self._candidates(snapshot, budget)
        # Group by request, rotate start each round for fairness.
        by_rid = {}
        for cand in candidates:
            by_rid[cand["rid"]] = cand
        rids = sorted(by_rid)
        if rids:
            start = self._cursor % len(rids)
            rids = rids[start:] + rids[:start]
            self._cursor = (start + 1) % len(rids)
        ordered = [by_rid[rid] for rid in rids]
        costs = {"PREFILL": None, "DECODE": 1, "REFRESH_GROUP": 0, "RELEASE": 0}
        # Prefill charges actual q (prompt tokens); build dynamic cost per candidate.
        plan = self._select_token_costs(ordered, snapshot, budget)
        return plan

    def _select_token_costs(self, ordered, snapshot, budget):
        # Replace prefill cost placeholder with actual prompt length per candidate.
        costs = {}
        for cand in ordered:
            if cand["kind"] == "PREFILL":
                costs[cand["rid"]] = cand["P"]
            elif cand["kind"] == "DECODE":
                costs[cand["rid"]] = int(budget.get("decode_tokens", 1))
            else:
                costs[cand["rid"]] = 0
        return self._select_with_map(ordered, snapshot, budget, costs)

    def _select_with_map(self, ordered, snapshot, budget, costs_by_rid):
        # Reuse shared selection by wrapping token_costs lookup on rid; duplicate logic minimal.
        max_actions = int(budget.get("max_actions", 4))
        budget_view = dict(budget)
        if "memory_free" in budget:
            budget_view["free"] = dict(budget["memory_free"])
        refresh_limit = min(self.max_refresh_inflight,
                            int(budget.get("max_refresh_inflight", self.max_refresh_inflight)))
        refresh_inflight = self._inflight_refresh(snapshot)
        remaining_tokens = int(budget.get("token_budget", self.token_budget))
        selected = []
        selected_rids = set()
        decisions = []
        candidate_labels = [f"{c['rid']}:{c['kind']}" for c in ordered]
        refresh_candidates = [f"{c['rid']}:{c['kind']}" for c in ordered if c["kind"] == "REFRESH_GROUP"]
        for cand in ordered:
            rid, kind = cand["rid"], cand["kind"]
            reason = None
            if rid in selected_rids:
                reason = "one_action_per_request"
            elif len(selected) >= max_actions:
                reason = "max_actions"
            elif kind == "REFRESH_GROUP" and refresh_inflight >= refresh_limit:
                reason = "max_refresh_inflight"
            else:
                cost = costs_by_rid.get(rid, 0)
                if cost > remaining_tokens:
                    reason = "token_budget"
                if reason is None:
                    ok, why = self._memory_ok(cand, budget_view)
                    if not ok:
                        reason = why
            if reason is not None:
                decisions.append({"rid": rid, "kind": kind, "selected": False,
                                  "reason": reason, "candidates": candidate_labels,
                                  "refresh_candidates": refresh_candidates})
                continue
            remaining_tokens -= costs_by_rid.get(rid, 0)
            selected.append(cand["action"])
            selected_rids.add(rid)
            if kind == "REFRESH_GROUP":
                refresh_inflight += 1
            decisions.append({"rid": rid, "kind": kind, "selected": True,
                              "reason": "selected", "candidates": candidate_labels})
        self.last_decisions = decisions
        return Plan(actions=selected, decisions=decisions, submit_mode=self.submit_mode)


class AwarePlanner(BasePlanner):
    def plan(self, snapshot: dict, budget: dict) -> Plan:
        candidates = self._candidates(snapshot, budget)
        timeout_rounds = int(budget.get("timeout_rounds", self.max_wait_rounds))
        now = snapshot.get("now_ns", 0)
        unit = max(int(budget.get("time_unit_ns", 1)), 1)

        def age_rounds(cand):
            last = cand["last_progress_ns"] or cand["arrival_ns"]
            return max(0, (now - last) // unit)

        def priority(cand):
            age = age_rounds(cand)
            boosted = age >= self.max_wait_rounds
            kind = cand["kind"]
            if boosted:
                group = 0
            elif kind == "DECODE" and age >= timeout_rounds - 1:
                group = 1  # decode about to time out
            elif kind == "REFRESH_GROUP":
                group = 2  # release staging before burning budget on prefill
            elif kind == "DECODE":
                group = 3
            elif kind == "PREFILL":
                group = 4
            else:
                group = 5
            # Prefer a cheaper dispatch within the same priority class;
            # oldest first once boosted, irrespective of cost.
            cost = cand["action"].estimated_duration_ns if self.costs and not boosted else 0
            return (group, -age if boosted and self.costs else 0, cost,
                    cand["arrival_ns"], cand["rid"])

        ordered = sorted(candidates, key=priority)
        # Reserve resources for at most one refresh before prefills by selection order.
        return self._select(ordered, snapshot, budget)


def make_planner(name: str, **kwargs) -> BasePlanner:
    if name == "fifo":
        return FIFOPlanner(**kwargs)
    if name == "token_budget":
        return TokenBudgetPlanner(**kwargs)
    if name == "aware":
        return AwarePlanner(**kwargs)
    raise ValueError(f"unknown scheduler {name!r}")
