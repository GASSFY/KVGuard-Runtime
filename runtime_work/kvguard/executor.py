"""T13 action/event types plus CPU FakeExecutor and single-stream GPUExecutor."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

ACTION_KINDS = ("PREFILL", "DECODE", "REFRESH_GROUP", "RELEASE")


@dataclass(frozen=True)
class Action:
    kind: str
    request_id: str
    generation: int
    estimated_new_bytes: int
    estimated_duration_ns: int
    payload: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"unknown action kind {self.kind!r}")
        if self.estimated_new_bytes < 0 or self.estimated_duration_ns < 0:
            raise ValueError("estimates must be non-negative")

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "request_id": self.request_id,
            "generation": self.generation,
            "estimated_new_bytes": self.estimated_new_bytes,
            "estimated_duration_ns": self.estimated_duration_ns,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class CompletionEvent:
    ticket: int
    action: Action
    virtual_ts_ns: int
    simulated: bool
    ok: bool = True
    error: str | None = None
    result: dict | None = None

    def to_dict(self) -> dict:
        return {
            "ticket": self.ticket,
            "action": self.action.to_dict(),
            "virtual_ts_ns": self.virtual_ts_ns,
            "simulated": self.simulated,
            "ok": self.ok,
            "error": self.error,
            "result": self.result,
        }


class FakeExecutor:
    """Virtual-time executor. Completions carry simulated=True and never enter GPU reports."""

    simulated = True

    def __init__(self, duration_fn=None, failure_fn=None, completion_order: str = "fifo"):
        if completion_order not in ("fifo", "reverse"):
            raise ValueError("completion_order must be fifo or reverse")
        self.duration_fn = duration_fn
        self.failure_fn = failure_fn
        self.completion_order = completion_order
        self._next_ticket = 1
        self._seq = 0
        self._pending: list[dict] = []
        self.submitted: list[dict] = []
        self.completed: list[dict] = []

    def submit(self, actions: list[Action], now_ns: int) -> list[int]:
        tickets = []
        for action in actions:
            ticket = self._next_ticket
            self._next_ticket += 1
            duration = (self.duration_fn(action) if self.duration_fn is not None
                        else action.estimated_duration_ns)
            if duration < 0:
                raise ValueError("duration must be non-negative")
            error = self.failure_fn(action) if self.failure_fn is not None else None
            entry = {
                "ticket": ticket,
                "seq": self._seq,
                "action": action,
                "submit_ns": int(now_ns),
                "due_ns": int(now_ns) + int(duration),
                "error": error,
            }
            self._seq += 1
            self._pending.append(entry)
            self.submitted.append({
                "ticket": ticket, "action": action.to_dict(),
                "submit_ns": int(now_ns), "due_ns": entry["due_ns"], "simulated": True,
            })
            tickets.append(ticket)
        return tickets

    def poll(self, now_ns: int) -> list[CompletionEvent]:
        due = [entry for entry in self._pending if entry["due_ns"] <= now_ns]
        if self.completion_order == "reverse":
            due.sort(key=lambda entry: (entry["due_ns"], entry["ticket"]), reverse=True)
        else:
            due.sort(key=lambda entry: (entry["due_ns"], entry["ticket"]))
        events = []
        due_ids = {entry["ticket"] for entry in due}
        self._pending = [entry for entry in self._pending if entry["ticket"] not in due_ids]
        for entry in due:
            error = entry["error"]
            event = CompletionEvent(
                ticket=entry["ticket"],
                action=entry["action"],
                virtual_ts_ns=int(now_ns),
                simulated=True,
                ok=error is None,
                error=error,
            )
            events.append(event)
            self.completed.append({
                "ticket": event.ticket, "action": event.action.to_dict(),
                "virtual_ts_ns": int(now_ns), "simulated": True,
                "ok": event.ok, "error": event.error,
            })
        return events

    def next_event_time(self) -> int | None:
        if not self._pending:
            return None
        return min(entry["due_ns"] for entry in self._pending)

    def pending_count(self) -> int:
        return len(self._pending)

    def pending_for(self, request_id: str) -> int:
        return sum(1 for entry in self._pending if entry["action"].request_id == request_id)


class GPUExecutor:
    """First-version single-stream executor: one action/request forward at a time, shared model."""

    simulated = False
    stream_label = 'cuda'

    def __init__(self, step_fn, clock_ns=time.perf_counter_ns):
        if not callable(step_fn):
            raise TypeError("step_fn must be callable")
        self.step_fn = step_fn
        self.clock_ns = clock_ns
        self._next_ticket = 1
        self._queued: list[dict] = []
        self.submitted: list[dict] = []

    def submit(self, actions: list[Action], now_ns: int) -> list[int]:
        tickets = []
        for action in actions:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._queued.append({"ticket": ticket, "action": action, "submit_ns": int(now_ns)})
            self.submitted.append({"ticket": ticket, "action": action.to_dict(),
                                   "submit_ns": int(now_ns), "simulated": self.simulated})
            tickets.append(ticket)
        return tickets

    def poll(self, now_ns: int) -> list[CompletionEvent]:
        if not self._queued:
            return []
        entry = self._queued.pop(0)  # strictly one request/action at a time
        action = entry["action"]
        try:
            result = self.step_fn(action)
            ok, error = True, None
        except Exception as exc:
            result, ok, error = None, False, f"{type(exc).__name__}: {exc}"
        return [CompletionEvent(
            ticket=entry["ticket"], action=action,
            virtual_ts_ns=int(self.clock_ns()), simulated=self.simulated,
            ok=ok, error=error, result=result if isinstance(result, dict) else None,
        )]

    def next_event_time(self) -> int | None:
        return None if not self._queued else 0

    def pending_for(self, request_id: str) -> int:
        return sum(e["action"].request_id == request_id for e in self._queued)

    def pending_count(self) -> int:
        return len(self._queued)
