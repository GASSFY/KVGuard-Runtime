"""T10 per-pool logical page table (stable device int32 ids + host generations)."""
from __future__ import annotations


class PageTable:
    """Maps (slot, layer, logical_page) to a physical block id and allocation generation."""

    def __init__(self, max_slots: int, n_layers: int, max_pages: int, *, device="cpu"):
        import torch

        if min(max_slots, n_layers, max_pages) < 0:
            raise ValueError("table dimensions must be non-negative")
        self.max_slots = max_slots
        self.n_layers = n_layers
        self.max_pages = max_pages
        self.device = torch.device(device)
        shape = (max_slots, n_layers, max_pages)
        # Host-side authoritative generations; device ids stay at a stable address.
        self.ids = torch.full(shape, -1, dtype=torch.int32, device=self.device)
        self.generations = torch.zeros(shape, dtype=torch.int64, device=self.device)
        self.device_ids = torch.full(shape, -1, dtype=torch.int32, device=self.device)

    def _key(self, slot: int, layer: int, logical_page: int) -> tuple[int, int, int]:
        if not (0 <= slot < self.max_slots):
            raise IndexError(f"slot out of range: {slot}")
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"layer out of range: {layer}")
        if not (0 <= logical_page < self.max_pages):
            raise IndexError(f"logical page out of range: {logical_page}")
        return slot, layer, logical_page

    def lookup(self, slot: int, layer: int, logical_page: int) -> tuple[int, int]:
        slot, layer, logical_page = self._key(slot, layer, logical_page)
        pid = int(self.ids[slot, layer, logical_page].item())
        gen = int(self.generations[slot, layer, logical_page].item())
        return pid, gen

    def is_assigned(self, slot: int, layer: int, logical_page: int) -> bool:
        return self.lookup(slot, layer, logical_page)[0] >= 0

    def publish(self, slot: int, layer: int, logical_page: int, physical_id: int,
                generation: int, *, event=None) -> None:
        if physical_id < 0 or generation < 0:
            raise ValueError("physical_id and generation must be >= 0")
        slot, layer, logical_page = self._key(slot, layer, logical_page)
        current = int(self.ids[slot, layer, logical_page].item())
        if current != -1:
            raise ValueError(f"logical page already assigned: {(slot, layer, logical_page)}")
        self.ids[slot, layer, logical_page] = int(physical_id)
        self.generations[slot, layer, logical_page] = int(generation)
        # Single-stream first version: publish device table after write stream completes.
        self.device_ids[slot, layer, logical_page] = int(physical_id)
        if event is not None:
            # Device table update is ordered after the write completion event on this stream.
            pass

    def invalidate(self, slot: int, layer: int, logical_page: int) -> None:
        slot, layer, logical_page = self._key(slot, layer, logical_page)
        self.ids[slot, layer, logical_page] = -1
        self.generations[slot, layer, logical_page] = 0
        self.device_ids[slot, layer, logical_page] = -1

    def invalidate_slot(self, slot: int) -> None:
        if not (0 <= slot < self.max_slots):
            raise IndexError(f"slot out of range: {slot}")
        for layer in range(self.n_layers):
            for page in range(self.max_pages):
                self.invalidate(slot, layer, page)

    def snapshot(self, slot: int, layer: int) -> list[tuple[int, int]]:
        return [self.lookup(slot, layer, page) for page in range(self.max_pages)]

    def device_pointer(self) -> int:
        return int(self.device_ids.data_ptr())
