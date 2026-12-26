"""T13 single-worker event loop: add/abort/tick/drain/shutdown with deterministic replay."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from runtime_work.kvguard.executor import ACTION_KINDS, Action
from runtime_work.kvguard.request import (
    CALIBRATING,
    CANCELLING,
    FAILED,
    FINISHING,
    PACKED,
    PREFILLING,
    REFRESHING,
    REFRESH_READY,
    RELEASED,
    REFRESHING as _REFRESHING,
    WAITING,
    Request,
    SlotTable,
)
from runtime_work.kvguard.trace import TraceRecorder


def trajectory_token(request_id: str, output_index: int) -> int:
    """Deterministic per-request fixed trajectory token independent of scheduling order."""
    payload = f"{request_id}:{output_index}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % 32000


DEFAULT_BUDGET = {
    "max_actions": 4,
    "durations": {"PREFILL": 4, "DECODE": 1, "REFRESH_GROUP": 3, "RELEASE": 1},
    "decode_bytes": 32 * 8 * 128 * 2 * 2,
    "refresh_group_bytes": 32 * 8 * 512 * 4 * 2,
}


@dataclass
class RequestMeta:
    rid: str
    prompt_fixture: str
    prompt_len: int
    max_new: int
    force_length: int | None
    cancel_trigger: int | None
    arrival_ns: int = 0


class DefaultPlanner:
    """Minimal phase-driven planner used when no T14 scheduler is supplied."""

    def plan(self, snapshot: dict, budget: dict) -> list[Action]:
        max_actions = int(budget.get("max_actions", 4))
        durations = budget.get("durations", DEFAULT_BUDGET["durations"])
        actions = []
        for rid, info in sorted(snapshot["requests"].items()):
            if len(actions) >= max_actions:
                break
            if info["in_flight"]:
                continue
            phase = info["phase"]
            req = info["request"]
            payload = {}
            if phase == PREFILLING:
                kind = "PREFILL"
                est_bytes = info["P"] * budget.get("prefill_token_bytes", 0)
            elif phase in (CALIBRATING, PACKED):
                if info["emitted"] >= info["max_new"]:
                    continue
                kind = "DECODE"
                est_bytes = budget.get("decode_bytes", DEFAULT_BUDGET["decode_bytes"])
            elif phase in (REFRESH_READY, REFRESHING):
                kind = "REFRESH_GROUP"
                payload = {"group": info.get("refresh_groups_done", 0),
                           "groups": info.get("refresh_groups_total", 1)}
                est_bytes = budget.get("refresh_group_bytes", DEFAULT_BUDGET["refresh_group_bytes"])
            elif phase in (FINISHING, CANCELLING, FAILED):
                kind = "RELEASE"
                est_bytes = 0
            else:
                continue
            actions.append(Action(
                kind=kind,
                request_id=rid,
                generation=req.generation,
                estimated_new_bytes=int(est_bytes),
                estimated_duration_ns=int(durations.get(kind, 1)),
                payload=payload,
            ))
        return actions


class Engine:
    def __init__(self, executor, scheduler=None, *, run_id: str = "run",
                 max_slots: int = 16, trace_mode: str = "diagnostic",
                 max_active_requests: int | None = None, clock_ns=None,
                 trajectory_fn=None, demand_fn=None):
        self.executor = executor
        self.scheduler = scheduler or DefaultPlanner()
        self.admission = getattr(self.scheduler, "admission", None)
        self.demand_fn = demand_fn
        self.reservations = {}
        if self.admission is not None and not callable(demand_fn):
            raise ValueError("memory admission requires demand_fn(request)")
        self.run_id = run_id
        self._trajectory_fn = trajectory_fn
        self.slots = SlotTable(max_slots)
        self.max_active_requests = max_active_requests if max_active_requests is not None else max_slots
        self.requests: dict[str, Request] = {}
        self.metas: dict[str, RequestMeta] = {}
        self._inbox: list[tuple[str, dict]] = []
        self._pending_cancels: dict[str, str] = {}
        self._in_flight: dict[str, dict] = {}
        self._committed_tickets: set[int] = set()
        self._now_ns = 0
        self._round = 0
        self.plans: list[dict] = []
        self.stale_events = 0
        self.duplicate_commits = 0
        self.idle_jumps = 0
        self.events_log: list[dict] = []
        self._trace = TraceRecorder(run_id, mode=trace_mode, clock_ns=lambda: self._now_ns)
        self._refresh_state: dict[str, dict] = {}
        self._forced_cancel_done: set[str] = set()

    # ---------------- public API ----------------
    def add(self, rid: str, *, prompt_fixture: str, prompt_len: int, max_new: int,
            arrival_step: int | None = None, arrival_ns: int | None = None,
            force_length: int | None = None, cancel_trigger: int | None = None) -> str:
        if rid in self.requests:
            raise ValueError(f"duplicate request id: {rid}")
        if (arrival_step is None) == (arrival_ns is None):
            raise ValueError("exactly one of arrival_step or arrival_ns is required")
        arrival = int(arrival_step if arrival_step is not None else arrival_ns)
        self._inbox.append(("add", {
            "rid": rid, "prompt_fixture": prompt_fixture, "prompt_len": prompt_len,
            "max_new": max_new, "force_length": force_length,
            "cancel_trigger": cancel_trigger, "arrival_ns": arrival,
        }))
        return rid

    def abort(self, rid: str, reason: str = "abort") -> None:
        self._inbox.append(("abort", {"rid": rid, "reason": reason}))

    def tick(self, now_ns: int | None = None, budget: dict | None = None) -> dict:
        if now_ns is not None:
            self._now_ns = int(now_ns)
        budget = {**DEFAULT_BUDGET, **(budget or {})}
        self._round += 1
        # 1. receive messages
        received_now = self._receive_messages()
        # 2. poll completion events and check generations (publish deferred until cancels)
        raw_events = self.executor.poll(self._now_ns)
        valid_events = []
        for event in raw_events:
            req = self.requests.get(event.action.request_id)
            if req is None or req.generation != event.action.generation:
                self.stale_events += 1
                continue
            if req.slot < 0 or req.slot >= self.slots.capacity:
                self.stale_events += 1
                continue
            valid_events.append(event)
        # 3. process cancellations and retirement before publishing new outputs
        cancelled_now = self._process_cancels()
        # 4. commit validated events (cancel wins over output publication in same round)
        completed_now = 0
        for event in valid_events:
            completed_now += int(self._commit(event))
        # 5. admission
        admitted_now = self._admit(now_ns=self._now_ns, budget=budget)
        # 6. plan
        snapshot = self._snapshot()
        planned = self.scheduler.plan(snapshot, budget)
        actions = self._validate_plan(planned, budget)
        # 7. submit
        tickets = []
        if actions:
            tickets = self.executor.submit(actions, self._now_ns)
            for action, ticket in zip(actions, tickets):
                self._in_flight[action.request_id] = {"ticket": ticket, "action": action}
                self._submit_side_effects(action, ticket, now_ns=self._now_ns)
            self.plans.append({
                "round": self._round, "now_ns": self._now_ns,
                "simulated": bool(getattr(self.executor, "simulated", False)),
                "actions": [action.to_dict() for action in actions],
            })
        # 8. trace flush / retention
        return {
            "round": self._round,
            "now_ns": self._now_ns,
            "received": received_now,
            "completed": completed_now,
            "cancelled": cancelled_now,
            "admitted": admitted_now,
            "submitted": len(actions),
        }

    def drain(self, budget: dict | None = None, max_rounds: int = 100000) -> dict:
        rounds = 0
        while self._has_unfinished():
            if rounds >= max_rounds:
                raise RuntimeError("drain exceeded max_rounds")
            before = self._round
            result = self.tick(now_ns=self._now_ns, budget=budget)
            rounds += 1
            progressed = any(result[key] for key in ("completed", "cancelled", "admitted", "submitted"))
            if not progressed:
                # Empty queue: wait for the next event instead of busy-looping time.
                nxt = self.executor.next_event_time()
                if nxt is not None and nxt > self._now_ns:
                    self._now_ns = nxt
                    self.idle_jumps += 1
                    continue
                # No runnable work and no future events: avoid infinite spin.
                if self._has_unfinished():
                    if self.admission and self.admission.wait_rounds:
                        continue
                    raise RuntimeError("stalled: unfinished requests without a future event")
        return {"rounds": rounds, "now_ns": self._now_ns, "idle_jumps": self.idle_jumps}

    def shutdown(self, budget: dict | None = None) -> dict:
        for rid, req in self.requests.items():
            if req.phase != RELEASED:
                req.cancel("shutdown")
        self.drain(budget=budget)
        summary = self.summary()
        return summary

    # ---------------- internals ----------------
    def _next_token(self, rid: str, output_index: int) -> int:
        if self._trajectory_fn is not None:
            meta = self.metas.get(rid)
            fixture = meta.prompt_fixture if meta is not None else rid
            return int(self._trajectory_fn(rid, output_index, fixture))
        return trajectory_token(rid, output_index)

    def _has_unfinished(self) -> bool:
        if self._inbox:
            return True
        if self._pending_cancels:
            return True
        if self._in_flight or getattr(self.executor, "pending_count", lambda: 0)() > 0:
            return True
        for req in self.requests.values():
            if req.phase != RELEASED:
                return True
        return False

    def _receive_messages(self) -> int:
        count = len(self._inbox)
        for kind, payload in self._inbox:
            if kind == "add":
                rid = payload["rid"]
                if rid in self.requests:
                    raise ValueError(f"duplicate request id: {rid}")
                max_new = payload["max_new"]
                if payload["force_length"] is not None:
                    max_new = int(payload["force_length"])
                req = Request(rid, payload["prompt_len"], max_new, payload["arrival_ns"])
                self.requests[rid] = req
                self.metas[rid] = RequestMeta(
                    rid=rid, prompt_fixture=payload["prompt_fixture"],
                    prompt_len=payload["prompt_len"], max_new=max_new,
                    force_length=payload["force_length"],
                    cancel_trigger=payload["cancel_trigger"],
                    arrival_ns=payload["arrival_ns"],
                )
                self._trace.record(request=rid, phase="arrival", step=0, L=req.P,
                                   stream=getattr(self.executor, "stream_label", "fake"),
                                   bytes_delta=0)
            elif kind == "abort":
                self._pending_cancels[payload["rid"]] = payload["reason"]
            else:
                raise ValueError(f"unknown message kind {kind}")
        self._inbox.clear()
        return count

    def _process_cancels(self) -> int:
        count = 0
        for rid, reason in list(self._pending_cancels.items()):
            req = self.requests.get(rid)
            del self._pending_cancels[rid]
            if req is None:
                continue
            before = req.phase
            req.cancel(reason, now_ns=self._now_ns)
            if req.phase != before:
                count += 1
        return count

    def _commit(self, event) -> bool:
        if event.ticket in self._committed_tickets:
            self.duplicate_commits += 1
            return False
        self._committed_tickets.add(event.ticket)
        action = event.action
        rid = action.request_id
        req = self.requests.get(rid)
        if req is None or req.generation != action.generation:
            self.stale_events += 1
            return False
        # clear matching in-flight record
        inflight = self._in_flight.get(rid)
        if inflight is not None and inflight.get("ticket") == event.ticket:
            del self._in_flight[rid]
        self._trace.record(request=rid, phase="commit", slot=req.slot, generation=req.generation,
                           step=req.emitted, L=req.L,
                           stream=getattr(self.executor, "stream_label", "fake"),
                           pair_id=event.ticket,
                           bytes_delta=action.estimated_new_bytes,
                           action_kind=("PREFILL_CHUNK" if action.kind == "PREFILL"
                                        and "prefilled" in (event.result or {}) else action.kind))
        # Cancel/finish priority: discard outputs for terminal/cancelling requests,
        # except the RELEASE action that actually performs slot/resource cleanup.
        if action.kind != "RELEASE" and req.phase in (CANCELLING, FINISHING, FAILED):
            return True
        if not event.ok:
            if action.kind == "RELEASE":
                raise RuntimeError(f"release failed for {rid}: {event.error}")
            req.fail(event.error or "action_failed", now_ns=self._now_ns)
            return True
        result = event.result or {}
        if action.kind == "PREFILL" and "prefilled" in result:
            end = result["prefilled"]
            if type(end) is not int or not req.prefilled < end < req.P or "token" in result:
                req.fail("invalid_prefill_chunk", now_ns=self._now_ns)
            else:
                req.prefilled = end
                req.last_progress_ns = self._now_ns
            return True
        if not event.simulated and action.kind in ("PREFILL", "DECODE") and result.get("token") is None:
            req.fail("missing_model_token", now_ns=self._now_ns)
            return True
        if action.kind == "PREFILL":
            req.q_stats = result.get("q_stats")
            token = event.result.get("token") if event.result else None
            if token is None:
                token = self._next_token(rid, 0)
            req.complete_prefill(token, now_ns=self._now_ns)
            self._record_output(req, token)
            if req.emitted >= req.max_new:
                req.finish("max_new", now_ns=self._now_ns)
            self._maybe_trigger_cancel(req)
            return True
        if action.kind == "DECODE":
            token = event.result.get("token") if event.result else None
            if token is None:
                token = self._next_token(rid, req.emitted)
            req.append_decode(token, now_ns=self._now_ns)
            self._record_output(req, token)
            if req.phase == REFRESH_READY:
                self._refresh_state[rid] = {"groups_done": 0,
                                            "groups_total": int(action.payload.get("groups", 1))}
            if req.emitted >= req.max_new and req.phase != REFRESH_READY:
                req.finish("max_new", now_ns=self._now_ns)
            self._maybe_trigger_cancel(req)
            return True
        if action.kind == "REFRESH_GROUP":
            state = self._refresh_state.setdefault(
                rid, {"groups_done": 0, "groups_total": int(action.payload.get("groups", 1))})
            state["groups_done"] = max(state["groups_done"], int(action.payload.get("group", 0)) + 1)
            if state["groups_done"] >= state["groups_total"]:
                if req.phase == REFRESHING:
                    levels = result.get("levels")
                    if not event.simulated and levels is None:
                        req.fail("missing_precision_map", now_ns=self._now_ns)
                    else:
                        req.finish_refresh(levels=levels, now_ns=self._now_ns)
                        demand = self.reservations.get(rid)
                        if demand is not None and result.get("staging_released"):
                            amount = demand.pools.pop("stage", 0)
                            if amount:
                                self.admission.pools["stage"].unreserve(amount)
                self._refresh_state.pop(rid, None)
            if req.emitted >= req.max_new and req.phase == PACKED:
                req.finish("max_new", now_ns=self._now_ns)
            return True
        if action.kind == "RELEASE":
            if req.phase in (FINISHING, CANCELLING, FAILED):
                req.release_resources()
                self.slots.unbind(req.slot, req.generation, req)
                demand = self.reservations.pop(rid, None)
                if demand is not None:
                    for name, amount in demand.pools.items():
                        self.admission.pools[name].unreserve(amount)
                    self.admission.workspace_used -= demand.workspace_bytes
                self._trace.record(request=rid, phase="free", slot=req.slot,
                                   generation=req.generation, step=req.emitted, L=req.L,
                                   stream="cpu", pair_id=event.ticket, bytes_delta=-abs(action.estimated_new_bytes))
                self._trace.record(request=rid, phase="finish", slot=req.slot,
                                   generation=req.generation, step=req.emitted, L=req.L,
                                   stream="cpu", bytes_delta=0)
            return True
        raise ValueError(f"unknown action kind {action.kind}")

    def _record_output(self, req: Request, token: int) -> None:
        # Stored on request trajectory history (not global state).
        if not hasattr(req, "outputs"):
            req.outputs = []
        req.outputs.append(int(token))

    def _maybe_trigger_cancel(self, req: Request) -> None:
        meta = self.metas.get(req.request_id)
        if meta is None or meta.cancel_trigger is None:
            return
        if req.request_id in self._forced_cancel_done:
            return
        if req.emitted >= meta.cancel_trigger:
            self._forced_cancel_done.add(req.request_id)
            self._pending_cancels[req.request_id] = "cancel_trigger"

    def _admit(self, *, now_ns: int, budget: dict) -> int:
        max_active = int(budget.get("max_active_requests", self.max_active_requests))
        admitted = 0
        waiting = [rid for rid, req in self.requests.items() if req.phase == WAITING]
        waiting.sort(key=lambda rid: (self.metas[rid].arrival_ns, rid))
        for rid in waiting:
            if self.slots.occupied() >= min(self.slots.capacity, max_active):
                break
            free_slots = [s for s in range(self.slots.capacity) if not self.slots._slots[s].bound]
            if not free_slots:
                break
            req = self.requests[rid]
            check = getattr(self.scheduler, "admission_error", None)
            reason = check(req, budget) if check else None
            if not reason and self.admission is not None:
                demand = self.demand_fn(req)
                if demand.workspace_bytes < 0 or any(n < 0 for n in demand.pools.values()):
                    raise ValueError("negative memory demand")
                accepted, status = self.admission.admit_request(rid, demand)
                if status == "wait":
                    continue
                if accepted:
                    # Conservative whole-request reservation, including workspace.
                    self.reservations[rid] = demand
                else:
                    reason = status
            if reason:
                req.fail(reason, now_ns=now_ns)
                req.release_resources()
                self._trace.record(request=rid, phase="finish", step=0, L=req.P,
                                   stream="cpu", bytes_delta=0)
                continue
            slot = free_slots[0]
            gen = self.slots.bind(slot, rid)
            self.requests[rid].admit(slot, gen, now_ns=now_ns)
            self._trace.record(request=rid, phase="admit", slot=slot, generation=gen,
                               step=0, L=self.requests[rid].P, stream="cpu", bytes_delta=0)
            admitted += 1
        return admitted

    def _snapshot(self) -> dict:
        reqs = {}
        for rid, req in self.requests.items():
            meta = self.metas[rid]
            inflight = self._in_flight.get(rid)
            reqs[rid] = {
                "request": req,
                "phase": req.phase,
                "P": req.P,
                "W": req.W,
                "L": req.L,
                "emitted": req.emitted,
                "max_new": req.max_new,
                "boundary": req.boundary,
                "slot": req.slot,
                "generation": req.generation,
                "arrival_ns": meta.arrival_ns,
                "last_progress_ns": req.last_progress_ns if req.last_progress_ns is not None else meta.arrival_ns,
                "in_flight": inflight is not None,
                "inflight_kind": inflight["action"].kind if inflight is not None else None,
                "cancelled": req.cancelled,
                "refresh_groups_done": self._refresh_state.get(rid, {}).get("groups_done", 0),
                "refresh_groups_total": self._refresh_state.get(rid, {}).get("groups_total", 1),
            }
        return {
            "now_ns": self._now_ns,
            "requests": reqs,
            "free_slots": self.slots.capacity - self.slots.occupied(),
            "slots": self.slots.capacity,
        }

    def _validate_plan(self, planned, budget: dict) -> list[Action]:
        actions = []
        max_actions = int(budget.get("max_actions", 4))
        seen = set()
        # Adapt scheduler returning a Plan object with .actions.
        if hasattr(planned, "actions"):
            planned = planned.actions
        planned = list(planned)
        for action in planned:
            if len(actions) >= max_actions:
                break
            if not isinstance(action, Action):
                raise ValueError("planner returned non-Action")
            rid = action.request_id
            req = self.requests.get(rid)
            if req is None:
                raise ValueError(f"plan references unknown request {rid}")
            if rid in seen or rid in self._in_flight or self.executor.pending_for(rid) > 0:
                # At most one uncommitted write action per request.
                continue
            if action.generation != req.generation:
                continue
            phase = req.phase
            allowed = (
                (action.kind == "PREFILL" and phase == PREFILLING)
                or (action.kind == "DECODE" and phase in (CALIBRATING, PACKED))
                or (action.kind == "REFRESH_GROUP" and phase in (REFRESH_READY, REFRESHING))
                or (action.kind == "RELEASE" and phase in (FINISHING, CANCELLING, FAILED))
            )
            if not allowed:
                continue
            if action.kind == "DECODE" and req.emitted >= req.max_new:
                continue
            seen.add(rid)
            actions.append(action)
        return actions

    def _submit_side_effects(self, action: Action, ticket: int, *, now_ns: int) -> None:
        req = self.requests[action.request_id]
        phase_map = {"PREFILL": "prefill", "DECODE": "decode",
                     "REFRESH_GROUP": "pack_group", "RELEASE": "free"}
        self._trace.record(
            request=action.request_id, phase=phase_map[action.kind],
            slot=req.slot, generation=req.generation, step=req.emitted, L=req.L,
            stream=getattr(self.executor, "stream_label", "fake"),
            pair_id=ticket, bytes_delta=action.estimated_new_bytes,
        )
        if action.kind == "REFRESH_GROUP" and req.phase == REFRESH_READY:
            req.start_refresh(now_ns=now_ns)
            total = int(action.payload.get("groups", 1))
            self._refresh_state[req.request_id] = {"groups_done": 0, "groups_total": total}

    # ---------------- reporting ----------------
    def next_event_time(self):
        return self.executor.next_event_time()

    def request_outputs(self, rid: str) -> list[int]:
        req = self.requests[rid]
        return list(getattr(req, "outputs", []))

    def summary(self) -> dict:
        requests = []
        for rid, req in sorted(self.requests.items()):
            requests.append({
                "rid": rid,
                "request_id": rid,
                "phase": req.phase,
                "slot": req.slot,
                "generation": req.generation,
                "P": req.P,
                "W": req.W,
                "L": req.L,
                "emitted": req.emitted,
                "max_new": req.max_new,
                "boundary": req.boundary,
                "cancelled": req.cancelled,
                "final_reason": req.final_reason,
                "arrival_ns": req.arrival_ns,
                "last_progress_ns": req.last_progress_ns,
                "outputs": self.request_outputs(rid),
                "prompt_fixture": self.metas[rid].prompt_fixture,
            })
        return {
            "run_id": self.run_id,
            "simulated": bool(getattr(self.executor, "simulated", False)),
            "rounds": self._round,
            "now_ns": self._now_ns,
            "stale_events": self.stale_events,
            "duplicate_commits": self.duplicate_commits,
            "idle_jumps": self.idle_jumps,
            "requests": requests,
        }

    def write_outputs(self, output_dir: str | Path) -> dict:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plans_path = out / "plans.jsonl"
        events_path = out / "events.jsonl"
        requests_path = out / "requests.jsonl"
        with plans_path.open("w", encoding="utf-8") as handle:
            for row in self.plans:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        self._trace.write_jsonl(events_path)
        with requests_path.open("w", encoding="utf-8") as handle:
            for row in self.summary()["requests"]:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return {"plans": str(plans_path), "events": str(events_path),
                "requests": str(requests_path)}
