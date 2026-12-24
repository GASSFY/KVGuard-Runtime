"""T09 deferred retirement queue: reclaim only after in-flight events complete."""
from __future__ import annotations

from runtime_work.kvguard.memory.pool import (
    DoubleFreeError,
    EventPending,
    StaleReference,
    RETIRING,
)


class RetireQueue:
    def __init__(self, pool, failpoints=None):
        self.pool = pool
        self.failpoints = failpoints
        self._entries: list[dict] = []
        self.stale_callbacks = 0
        self.reclaimed = 0

    @property
    def pending_count(self) -> int:
        return len(self._entries)

    def defer(self, ref, events=()) -> None:
        slot = self.pool._check_ref(ref, allow_free=True)
        if slot.state != RETIRING:
            raise ValueError(f"defer requires RETIRING block, got {slot.state}")
        event_list = list(events)
        if slot.last_event is not None and slot.last_event not in event_list:
            event_list.append(slot.last_event)
        self._entries.append({"ref": ref, "events": event_list})

    def _events_done(self, entry: dict) -> bool:
        for event in entry["events"]:
            query = getattr(event, "query", None)
            if query is not None and not query():
                return False
        ref = entry["ref"]
        _, slot = None, None
        if self.pool.is_current(ref):
            slot = self.pool._slots[ref.id]
            if slot.last_event is not None and hasattr(slot.last_event, "query"):
                if not slot.last_event.query():
                    return False
        return True

    def poll(self) -> int:
        """Reclaim entries whose all read/write events are complete; return count."""
        reclaimed_now = 0
        remaining = []
        for entry in self._entries:
            if not self._events_done(entry):
                remaining.append(entry)
                continue
            ref = entry["ref"]
            if not self.pool.is_current(ref):
                # A stale callback must never touch a reused slot.
                self.stale_callbacks += 1
                continue
            try:
                self.pool.reclaim(ref)
            except (StaleReference, DoubleFreeError, EventPending):
                self.stale_callbacks += 1
            else:
                self.reclaimed += 1
                reclaimed_now += 1
                if self.failpoints is not None:
                    self.failpoints.hit("after_old_retire", ref.pool.pool_id, ref.id, ref.generation)
        self._entries = remaining
        return reclaimed_now

    def deliver_event(self, ref, event, *, complete: bool = True) -> bool:
        """Deliver one (possibly duplicate/old) completion callback.

        Returns True only when the ref still names the current slot generation;
        stale callbacks are counted and never mutate the current owner's block.
        """
        if not self.pool.is_current(ref):
            self.stale_callbacks += 1
            return False
        if complete and hasattr(event, "complete"):
            event.complete()
        elif complete and hasattr(event, "set"):
            event.set()
        self.poll()
        return True
