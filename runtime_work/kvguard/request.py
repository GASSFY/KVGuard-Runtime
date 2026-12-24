"""T09 request state machine and slot/generation table."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from runtime_work.kvguard.positions import boundary, validate_max_new, validate_prompt_length

WAITING = "WAITING"
PREFILLING = "PREFILLING"
CALIBRATING = "CALIBRATING"
REFRESH_READY = "REFRESH_READY"
REFRESHING = "REFRESHING"
PACKED = "PACKED"
FINISHING = "FINISHING"
CANCELLING = "CANCELLING"
FAILED = "FAILED"
RELEASED = "RELEASED"

PHASES = (
    WAITING,
    PREFILLING,
    CALIBRATING,
    REFRESH_READY,
    REFRESHING,
    PACKED,
    FINISHING,
    CANCELLING,
    FAILED,
    RELEASED,
)
ACTIVE_PHASES = (WAITING, PREFILLING, CALIBRATING, REFRESH_READY, REFRESHING, PACKED)
TERMINAL_PHASES = (FINISHING, CANCELLING, FAILED)
ALLOWED = {
    WAITING: {PREFILLING, CANCELLING, FAILED},
    PREFILLING: {CALIBRATING, FINISHING, CANCELLING, FAILED},
    CALIBRATING: {REFRESH_READY, FINISHING, CANCELLING, FAILED},
    REFRESH_READY: {REFRESHING, FINISHING, CANCELLING, FAILED},
    REFRESHING: {PACKED, FINISHING, CANCELLING, FAILED},
    PACKED: {FINISHING, CANCELLING, FAILED},
    FINISHING: {RELEASED},
    CANCELLING: {RELEASED},
    FAILED: {RELEASED},
    RELEASED: set(),
}


class InvalidTransition(ValueError):
    pass


class ResourceBusyError(RuntimeError):
    pass


class SlotInUseError(RuntimeError):
    pass


class StaleSlotError(ValueError):
    pass


class Request:
    def __init__(self, request_id: str, P: int, max_new: int, arrival_ns: int = 0):
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        self.request_id = request_id
        self.P = validate_prompt_length(P)
        self.max_new = validate_max_new(max_new)
        self.arrival_ns = int(arrival_ns)
        self.phase = WAITING
        self.slot = -1
        self.generation = -1
        self.W = 0
        self.emitted = 0
        self.next_token: int | None = None
        self.boundary = boundary(self.P)
        self.q_stats = None
        self.levels = None
        self.page_table = None
        self.pending_events: list = []
        self.cancelled = False
        self.last_progress_ns: int | None = None
        self.final_reason: str | None = None

    @property
    def L(self) -> int:
        return self.P + self.W

    def transition(self, target: str, *, reason: str | None = None, now_ns: int | None = None) -> None:
        if target not in PHASES:
            raise InvalidTransition(f"unknown phase {target!r}")
        if target not in ALLOWED[self.phase]:
            raise InvalidTransition(f"illegal transition {self.phase} -> {target}")
        if target == RELEASED and self.pending_events:
            raise ResourceBusyError("cannot release while in-flight events remain")
        self.phase = target
        if reason is not None:
            self.final_reason = reason
        if now_ns is not None:
            self.last_progress_ns = int(now_ns)

    def admit(self, slot: int, generation: int, now_ns: int = 0) -> None:
        if slot < 0 or generation < 0:
            raise ValueError("slot and generation must be >= 0")
        self.transition(PREFILLING, now_ns=now_ns)
        self.slot = int(slot)
        self.generation = int(generation)

    def complete_prefill(self, first_token: int, now_ns: int = 0) -> None:
        self.transition(CALIBRATING, now_ns=now_ns)
        self.W = 0
        self.emitted = 1
        self.next_token = int(first_token)

    def mark_refresh_ready(self, now_ns: int = 0) -> None:
        if self.phase != CALIBRATING:
            raise InvalidTransition(f"mark_refresh_ready requires CALIBRATING, got {self.phase}")
        if self.L != self.boundary:
            raise InvalidTransition(
                f"request at L={self.L} cannot become REFRESH_READY before boundary={self.boundary}"
            )
        self.transition(REFRESH_READY, now_ns=now_ns)

    def append_decode(self, next_token: int, now_ns: int = 0) -> None:
        """Commit one appended KV token after an output; pauses at refresh boundary."""
        if self.phase not in (CALIBRATING, PACKED):
            raise InvalidTransition(f"append_decode not allowed in phase {self.phase}")
        if self.W + 1 > self.max_new - 1 and self.phase == PACKED:
            # M outputs need M-1 appends; callers stop at max_new before this asserts elsewhere.
            pass
        if self.phase == CALIBRATING and self.L >= self.boundary:
            raise InvalidTransition("request reached refresh boundary and must refresh first")
        if self.phase == CALIBRATING and self.W + 1 > self.boundary - self.P:
            raise InvalidTransition("decode step would pass boundary without refresh")
        self.W += 1
        self.emitted += 1
        self.next_token = int(next_token)
        if now_ns:
            self.last_progress_ns = int(now_ns)
        if self.phase == CALIBRATING and self.L == self.boundary:
            self.transition(REFRESH_READY, now_ns=now_ns)

    def start_refresh(self, now_ns: int = 0) -> None:
        self.transition(REFRESHING, now_ns=now_ns)

    def finish_refresh(self, levels=None, now_ns: int = 0) -> None:
        self.transition(PACKED, now_ns=now_ns)
        if levels is not None:
            self.levels = levels

    def finish(self, reason: str = "completed", now_ns: int = 0) -> None:
        if self.phase == RELEASED:
            raise InvalidTransition("request already RELEASED")
        if self.phase in TERMINAL_PHASES:
            if self.phase == FINISHING:
                return
            raise InvalidTransition(f"cannot finish from {self.phase}")
        self.transition(FINISHING, reason=reason, now_ns=now_ns)

    def fail(self, reason: str, now_ns: int = 0) -> None:
        if self.phase in (RELEASED, FAILED):
            if self.phase == FAILED:
                return
            raise InvalidTransition("request already RELEASED")
        if self.phase in (FINISHING, CANCELLING):
            raise InvalidTransition(f"cannot fail from {self.phase}")
        self.transition(FAILED, reason=reason, now_ns=now_ns)

    def cancel(self, reason: str = "cancelled", now_ns: int = 0) -> None:
        if self.phase in (CANCELLING, FINISHING, FAILED, RELEASED):
            # Duplicate cancellation is idempotent; terminal phases keep their state.
            if self.phase == CANCELLING:
                self.cancelled = True
            return
        self.cancelled = True
        self.transition(CANCELLING, reason=reason, now_ns=now_ns)

    def add_pending_event(self, event) -> None:
        self.pending_events.append(event)

    def poll_pending_events(self) -> int:
        remaining = []
        for event in self.pending_events:
            query = getattr(event, "query", None)
            if query is not None and query():
                continue
            remaining.append(event)
        self.pending_events = remaining
        return len(remaining)

    def release_resources(self, reason: str | None = None) -> None:
        if self.phase not in TERMINAL_PHASES:
            raise InvalidTransition(f"release_resources requires terminal phase, got {self.phase}")
        if self.pending_events:
            raise ResourceBusyError("pending GPU events must finish before RELEASED")
        self.transition(RELEASED, reason=reason)


@dataclass
class _SlotEntry:
    bound: bool = False
    request_id: str | None = None
    generation: int = 0


class SlotTable:
    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._slots = [_SlotEntry() for _ in range(capacity)]

    def _check(self, slot: int) -> _SlotEntry:
        if not 0 <= slot < self.capacity:
            raise StaleSlotError(f"slot out of range: {slot}")
        return self._slots[slot]

    def bind(self, slot: int, request_id: str) -> int:
        entry = self._check(slot)
        if entry.bound:
            raise SlotInUseError(f"slot {slot} is still bound to {entry.request_id!r}")
        entry.generation += 1
        entry.bound = True
        entry.request_id = request_id
        return entry.generation

    def unbind(self, slot: int, generation: int, request: Request) -> None:
        entry = self._check(slot)
        if not entry.bound or entry.generation != generation or entry.request_id != request.request_id:
            raise StaleSlotError("slot generation/id mismatch")
        if request.phase != RELEASED:
            raise ResourceBusyError(f"request phase {request.phase} not RELEASED")
        if request.pending_events:
            raise ResourceBusyError("request still has pending events")
        entry.bound = False
        entry.request_id = None

    def occupied(self) -> int:
        return sum(1 for entry in self._slots if entry.bound)
