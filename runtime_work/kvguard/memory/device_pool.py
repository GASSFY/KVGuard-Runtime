"""T10 fixed-spec paged pools with per-pool tables and transactional page publishes."""
from __future__ import annotations

from dataclasses import dataclass

from runtime_work.kvguard.memory.pool import BlockPool, RETIRING, WRITING, READY
from runtime_work.kvguard.memory.table import PageTable


@dataclass(frozen=True)
class PoolSpec:
    name: str
    shape_per_page: tuple[int, ...]
    dtype: str = "int32"
    alignment_words: int = 128  # record only; fixed-size first version

    def numel(self) -> int:
        total = 1
        for dim in self.shape_per_page:
            total *= dim
        return total


class FixedSpecPool:
    """One fixed-spec pool: backing tensor, BlockPool allocator and per-pool page table."""

    def __init__(self, spec: PoolSpec, capacity_pages: int, max_slots: int, n_layers: int,
                 max_pages: int, *, device="cpu"):
        import torch

        self.spec = spec
        self.device = torch.device(device)
        dtype = getattr(torch, spec.dtype)
        self.tensor = torch.zeros((capacity_pages,) + spec.shape_per_page, dtype=dtype, device=self.device)
        self.blocks = BlockPool(capacity_pages, pool_id=spec.name)
        self.table = PageTable(max_slots, n_layers, max_pages, device=self.device)
        self._pending: dict[tuple[int, int, int], object] = {}
        self._refs: dict[tuple[int, int, int], object] = {}

    def _key(self, slot: int, layer: int, logical_page: int) -> tuple[int, int, int]:
        if not (0 <= slot < self.table.max_slots):
            raise IndexError(f"slot out of range: {slot}")
        if not (0 <= layer < self.table.n_layers):
            raise IndexError(f"layer out of range: {layer}")
        if not (0 <= logical_page < self.table.max_pages):
            raise IndexError(f"logical page out of range: {logical_page}")
        return slot, layer, logical_page

    def reserve(self, slot: int, layer: int, logical_page: int, owner: str = "page"):
        key = self._key(slot, layer, logical_page)
        if key in self._pending or key in self._refs or self.table.is_assigned(*key):
            raise ValueError(f"page already reserved or assigned: {key}")
        ref = self.blocks.allocate_many(1, owner=owner)[0]
        self._pending[key] = ref
        return ref

    def write_pending(self, slot: int, layer: int, logical_page: int, data) -> None:
        import torch

        key = self._key(slot, layer, logical_page)
        if key not in self._pending:
            raise KeyError(f"page not reserved: {key}")
        ref = self._pending[key]
        value = torch.as_tensor(data, dtype=self.tensor.dtype, device=self.device)
        if tuple(value.shape) != tuple(self.spec.shape_per_page):
            raise ValueError(f"page shape mismatch: got {tuple(value.shape)}, expected {self.spec.shape_per_page}")
        self.tensor[ref.id].copy_(value)

    def publish_pending(self, slot: int, layer: int, logical_page: int, *, event=None) -> object:
        key = self._key(slot, layer, logical_page)
        if key not in self._pending:
            raise KeyError(f"page not reserved: {key}")
        ref = self._pending[key]
        self.blocks.mark_ready(ref, event=event)
        self.table.publish(slot, layer, logical_page, ref.id, ref.generation, event=event)
        self._refs[key] = ref
        del self._pending[key]
        return ref

    def rollback_pending(self, slot: int, layer: int, logical_page: int, retire_queue=None) -> None:
        key = self._key(slot, layer, logical_page)
        ref = self._pending.pop(key, None)
        if ref is None:
            return
        slot_row = self.blocks._slots[ref.id]
        if slot_row.state in (WRITING, READY):
            self.blocks.cancel_writing(ref)
        if slot_row.state == RETIRING:
            if retire_queue is not None:
                retire_queue.defer(ref)
            else:
                if slot_row.last_event is not None and hasattr(slot_row.last_event, "query"):
                    if not slot_row.last_event.query():
                        raise RuntimeError("rollback has pending event; supply retire_queue")
                self.blocks.reclaim(ref)

    def seal(self, slot: int, layer: int, logical_page: int, data, *, event=None,
             retire_queue=None):
        """reserve -> write -> record event -> publish; any failure rolls back reservation."""
        key = self._key(slot, layer, logical_page)
        self.reserve(slot, layer, logical_page)
        try:
            self.write_pending(slot, layer, logical_page, data)
            return self.publish_pending(slot, layer, logical_page, event=event)
        except Exception:
            self.rollback_pending(slot, layer, logical_page, retire_queue=retire_queue)
            raise

    def lookup(self, slot: int, layer: int, logical_page: int) -> tuple[int, int]:
        key = self._key(slot, layer, logical_page)
        pid, gen = self.table.lookup(slot, layer, logical_page)
        if pid < 0:
            return -1, 0
        ref = self._refs.get(key)
        if ref is None or ref.id != pid or ref.generation != gen:
            return -1, 0
        if not self.blocks.is_current(ref) or self.blocks._slots[pid].generation != gen:
            return -1, 0
        return pid, gen

    def read_page(self, slot: int, layer: int, logical_page: int):
        key = self._key(slot, layer, logical_page)
        pid, _ = self.lookup(slot, layer, logical_page)
        if pid < 0:
            raise KeyError(f"page missing or stale: {key}")
        return self.tensor[pid].clone()

    def release_page(self, slot: int, layer: int, logical_page: int, owner: str = "page",
                     retire_queue=None):
        key = self._key(slot, layer, logical_page)
        ref = self._refs.pop(key, None)
        if ref is None:
            raise KeyError(f"page not published: {key}")
        self.table.invalidate(slot, layer, logical_page)
        self.blocks.release(ref, owner=owner)
        if retire_queue is not None:
            retire_queue.defer(ref)
        else:
            slot_row = self.blocks._slots[ref.id]
            if slot_row.last_event is not None and hasattr(slot_row.last_event, "query"):
                if not slot_row.last_event.query():
                    raise RuntimeError("release requires retire_queue for pending events")
            self.blocks.reclaim(ref)
        return ref

    def release_slot(self, slot: int, owner: str = "page", retire_queue=None) -> list:
        released = []
        for layer in range(self.table.n_layers):
            for page in range(self.table.max_pages):
                key = (slot, layer, page)
                if key in self._refs:
                    released.append(self.release_page(slot, layer, page, owner=owner,
                                                      retire_queue=retire_queue))
        self.table.invalidate_slot(slot)
        return released

    def pending_count(self) -> int:
        return len(self._pending)


def seal_pages_atomic(targets, retire_queue=None, failpoints=None) -> list:
    """Reserve every target -> write all -> publish all; rollback all reservations on error.

    targets is a list of (pool, slot, layer, logical_page, data) tuples.
    """
    reserved = []
    try:
        for pool, slot, layer, page, data in targets:
            pool.reserve(slot, layer, page)
            reserved.append((pool, slot, layer, page))
        if failpoints is not None:
            failpoints.hit("after_reserve")
        for pool, slot, layer, page, data in targets:
            if failpoints is not None:
                failpoints.hit("during_write", pool.spec.name, slot, layer, page)
            pool.write_pending(slot, layer, page, data)
        if failpoints is not None:
            failpoints.hit("before_publish")
        refs = []
        for pool, slot, layer, page in reserved:
            refs.append(pool.publish_pending(slot, layer, page))
        return refs
    except Exception:
        for pool, slot, layer, page in reserved:
            if (slot, layer, page) in pool._pending:
                pool.rollback_pending(slot, layer, page, retire_queue=retire_queue)
        raise
