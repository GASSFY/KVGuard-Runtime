"""T09 paged KV BlockPool with generations, refcounts and deferred physical free."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

FREE = "FREE"
WRITING = "WRITING"
READY = "READY"
RETIRING = "RETIRING"
STATES = (FREE, WRITING, READY, RETIRING)


class AllocationError(RuntimeError):
    pass


class StaleReference(ValueError):
    pass


class DoubleReleaseError(RuntimeError):
    pass


class DoubleFreeError(RuntimeError):
    pass


class EventPending(RuntimeError):
    pass


class PoolInvariantError(AssertionError):
    pass


@dataclass(frozen=True)
class BlockRef:
    pool: "BlockPool"
    id: int
    generation: int


@dataclass
class BlockSlot:
    id: int
    state: str = FREE
    generation: int = 0
    refcount: int = 0
    owners: set = field(default_factory=set)
    last_event: object | None = None
    payload: object | None = None


class BlockPool:
    def __init__(self, capacity: int, pool_id: str = "pool"):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError("capacity must be a non-negative int")
        self.capacity = capacity
        self.pool_id = pool_id
        self._slots = [BlockSlot(i) for i in range(capacity)]
        self._free = deque(range(capacity))
        self.allocations = 0
        self.reclaims = 0

    def slot_state(self, ref: BlockRef) -> BlockSlot:
        self._check_ref(ref, allow_free=True)
        return self._slots[ref.id]

    def _check_ref(self, ref: BlockRef, *, allow_free: bool = False) -> BlockSlot:
        if not isinstance(ref, BlockRef):
            raise TypeError("ref must be BlockRef")
        if ref.pool is not self:
            raise ValueError("BlockRef belongs to another pool")
        if not 0 <= ref.id < self.capacity:
            raise StaleReference(f"block id out of range: {ref.id}")
        slot = self._slots[ref.id]
        if slot.generation != ref.generation:
            raise StaleReference(
                f"stale generation for block {ref.id}: ref={ref.generation} current={slot.generation}"
            )
        if slot.state == FREE and not allow_free:
            raise StaleReference(f"block {ref.id} generation {ref.generation} is already free")
        return slot

    def allocate_many(self, k: int, *, owner: str = "alloc") -> list[BlockRef]:
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("k must be a non-negative int")
        # Batch is all-or-nothing: check total free count before mutating any state.
        if k > len(self._free):
            raise AllocationError(f"requested {k} blocks, only {len(self._free)} free")
        refs = []
        for _ in range(k):
            idx = self._free.popleft()
            slot = self._slots[idx]
            slot.generation += 1
            slot.state = WRITING
            slot.refcount = 1
            slot.owners = {owner}
            slot.last_event = None
            slot.payload = None
            self.allocations += 1
            refs.append(BlockRef(self, idx, slot.generation))
        return refs

    def mark_ready(self, ref: BlockRef, event=None) -> None:
        slot = self._check_ref(ref)
        if slot.state != WRITING:
            raise ValueError(f"mark_ready requires WRITING, got {slot.state}")
        slot.state = READY
        slot.last_event = event

    def add_ref(self, ref: BlockRef, owner: str) -> None:
        slot = self._check_ref(ref)
        if slot.state not in (WRITING, READY):
            raise ValueError(f"cannot add ref in state {slot.state}")
        if owner in slot.owners:
            raise ValueError(f"owner {owner!r} already holds a reference")
        slot.refcount += 1
        slot.owners.add(owner)

    def release(self, ref: BlockRef, owner: str | None = None) -> None:
        slot = self._check_ref(ref)
        if slot.refcount <= 0:
            raise DoubleReleaseError(f"duplicate release for block {ref.id} generation {ref.generation}")
        if owner is not None and owner not in slot.owners:
            raise ValueError(f"owner {owner!r} does not hold block {ref.id}")
        removed = owner if owner is not None else sorted(slot.owners)[0]
        slot.owners.remove(removed)
        slot.refcount -= 1
        if slot.refcount == 0:
            slot.state = RETIRING

    def cancel_writing(self, ref: BlockRef) -> None:
        slot = self._check_ref(ref)
        if slot.state != WRITING:
            raise ValueError(f"cancel_writing requires WRITING, got {slot.state}")
        slot.state = RETIRING
        slot.refcount = 0
        slot.owners.clear()

    def set_payload(self, ref: BlockRef, payload) -> None:
        slot = self._check_ref(ref)
        slot.payload = payload

    def get_payload(self, ref: BlockRef):
        return self._check_ref(ref).payload

    def reclaim(self, ref: BlockRef) -> None:
        """Physical free: only for RETIRING generation and after GPU events complete."""
        if not isinstance(ref, BlockRef) or ref.pool is not self:
            raise ValueError("invalid BlockRef for pool")
        if not 0 <= ref.id < self.capacity:
            raise StaleReference(f"block id out of range: {ref.id}")
        slot = self._slots[ref.id]
        if slot.generation != ref.generation:
            raise StaleReference("cannot reclaim stale generation")
        if slot.state == FREE:
            raise DoubleFreeError(f"duplicate physical free for block {ref.id} generation {ref.generation}")
        if slot.state != RETIRING:
            raise ValueError(f"reclaim requires RETIRING, got {slot.state}")
        if slot.refcount != 0 or slot.owners:
            raise PoolInvariantError("retiring block still has references")
        if slot.last_event is not None and hasattr(slot.last_event, "query"):
            if not slot.last_event.query():
                raise EventPending(f"block {ref.id} still has pending GPU work")
        slot.state = FREE
        slot.payload = None
        self._free.append(ref.id)
        self.reclaims += 1

    def is_current(self, ref: BlockRef) -> bool:
        if not isinstance(ref, BlockRef) or ref.pool is not self:
            return False
        if not 0 <= ref.id < self.capacity:
            return False
        slot = self._slots[ref.id]
        return slot.generation == ref.generation and slot.state != FREE

    def counts(self) -> dict:
        out = {state: 0 for state in STATES}
        for slot in self._slots:
            out[slot.state] += 1
        return out

    def invariants(self) -> None:
        counts = self.counts()
        if sum(counts.values()) != self.capacity:
            raise PoolInvariantError("state sum != capacity")
        if len(self._free) != counts[FREE]:
            raise PoolInvariantError("free queue length != FREE count")
        if len(set(self._free)) != len(self._free):
            raise PoolInvariantError("duplicate ids in free queue")
        free_set = set(self._free)
        for slot in self._slots:
            if not 0 <= slot.id < self.capacity or slot.id != self._slots[slot.id].id:
                raise PoolInvariantError("slot index mismatch")
            if slot.state not in STATES:
                raise PoolInvariantError(f"bad state {slot.state}")
            if slot.state == FREE:
                if slot.id not in free_set or slot.refcount != 0 or slot.owners:
                    raise PoolInvariantError(f"FREE slot {slot.id} inconsistent")
            elif slot.state == RETIRING:
                if slot.refcount != 0 or slot.owners:
                    raise PoolInvariantError(f"RETIRING slot {slot.id} has refs")
                if slot.id in free_set:
                    raise PoolInvariantError(f"RETIRING slot {slot.id} still in free queue")
            else:
                if slot.refcount <= 0 or len(slot.owners) != slot.refcount:
                    raise PoolInvariantError(f"active slot {slot.id} refs/owners inconsistent")
                if slot.id in free_set:
                    raise PoolInvariantError(f"active slot {slot.id} in free queue")
