"""T03 memory ledger: point-in-time storage accounting with dedup and bandwidth metrics."""
from __future__ import annotations

from dataclasses import dataclass

NA = "N/A"
ACTIVE_PHASES = ("resident", "staging", "workspace", "model", "shared")
PHASE_TO_CATEGORY = {
    "resident": "cache",
    "staging": "cache",
    "workspace": "workspace",
    "model": "model",
    "shared": "shared",
}


def _non_negative_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class Entry:
    owner: str
    kind: str
    storage_id: str
    logical_bytes: int
    storage_bytes: int
    valid_bytes: int
    capacity_bytes: int
    phase: str
    device: str

    def __post_init__(self):
        for field_name in ("owner", "kind", "storage_id", "phase", "device"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string")
        for field_name in ("logical_bytes", "storage_bytes", "valid_bytes", "capacity_bytes"):
            _non_negative_int(field_name, getattr(self, field_name))


def make_storage_id(address: int, generation: int = 0) -> str:
    """Encode address plus allocation generation so freed and reused addresses differ."""
    if generation < 0:
        raise ValueError("generation must be >= 0")
    return f"0x{int(address):x}@g{int(generation)}"


def tensor_storage_id(tensor, generation: int = 0) -> str:
    """Storage identity for a tensor or view; views share one id, clones do not."""
    storage = tensor.untyped_storage()
    return make_storage_id(storage.data_ptr(), generation)


class Ledger:
    """Point-in-time snapshot. Underlying storage bytes are counted once per storage."""

    def __init__(self) -> None:
        self._entries: list[Entry] = []
        self._storages: dict[tuple[str, str], int] = {}
        self._storage_category: dict[tuple[str, str], str] = {}

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    def add(
        self,
        *,
        owner: str,
        kind: str,
        storage_id: str,
        logical_bytes: int,
        storage_bytes: int | None = None,
        valid_bytes: int = 0,
        capacity_bytes: int = 0,
        phase: str = "resident",
        device: str = "cpu",
    ) -> Entry:
        if phase not in PHASE_TO_CATEGORY:
            raise ValueError(f"Unsupported active phase: {phase!r}")
        if storage_bytes is None:
            storage_bytes = logical_bytes
        entry = Entry(
            owner=owner,
            kind=kind,
            storage_id=storage_id,
            logical_bytes=_non_negative_int("logical_bytes", logical_bytes),
            storage_bytes=_non_negative_int("storage_bytes", storage_bytes),
            valid_bytes=_non_negative_int("valid_bytes", valid_bytes),
            capacity_bytes=_non_negative_int("capacity_bytes", capacity_bytes),
            phase=phase,
            device=device,
        )
        key = (device, storage_id)
        category = PHASE_TO_CATEGORY[phase]
        if key in self._storages:
            if self._storages[key] != entry.storage_bytes:
                raise ValueError(
                    f"storage {key} reused with different storage_bytes "
                    f"({self._storages[key]} vs {entry.storage_bytes}); bump generation"
                )
            if self._storage_category[key] != category:
                raise ValueError(
                    f"storage {key} has conflicting categories "
                    f"{self._storage_category[key]} vs {category}"
                )
        else:
            self._storages[key] = entry.storage_bytes
            self._storage_category[key] = category
        self._entries.append(entry)
        return entry

    def unique_allocated_bytes(self) -> int:
        return sum(self._storages.values())

    def category_bytes(self) -> dict[str, int]:
        out = {"cache": 0, "workspace": 0, "model": 0, "shared": 0}
        for key, size in self._storages.items():
            out[self._storage_category[key]] += size
        return out

    def summary(self) -> dict:
        categories = self.category_bytes()
        return {
            "entries": len(self._entries),
            "unique_storages": len(self._storages),
            "unique_allocated_bytes": self.unique_allocated_bytes(),
            "valid_payload_bytes": sum(e.valid_bytes for e in self._entries),
            "logical_bytes": sum(e.logical_bytes for e in self._entries),
            "capacity_bytes": sum(e.capacity_bytes for e in self._entries),
            "by_category_bytes": categories,
            "internal_fragmentation": self.internal_fragmentation(),
            "padding_bytes": self.padding_bytes(),
        }

    def padding_bytes(self) -> int:
        """Allocated cache capacity attributed to active blocks minus logical payload needed."""
        active = [e for e in self._entries if e.capacity_bytes > 0]
        if not active:
            return 0
        logical = sum(e.logical_bytes for e in active)
        capacity = sum(e.capacity_bytes for e in active)
        return max(0, capacity - logical)

    def internal_fragmentation(self):
        """1 - valid block demand / capacity assigned to active blocks; N/A if no active capacity."""
        active = [e for e in self._entries if e.capacity_bytes > 0]
        capacity = sum(e.capacity_bytes for e in active)
        if capacity <= 0:
            return NA
        valid = sum(e.valid_bytes for e in active)
        return 1.0 - valid / capacity


def ratio_or_na(numerator: float, denominator: float):
    if denominator <= 0:
        return NA
    return numerator / denominator


def sealed_page_bits(sealed_bytes: int, k_elements: int, v_elements: int):
    """8 * actual sealed-page bytes / total sealed K and V elements; N/A if none."""
    total = k_elements + v_elements
    if total <= 0:
        return NA
    return 8.0 * sealed_bytes / total


def request_amortized_bits(
    resident_bytes: int,
    n_layers: int,
    n_kv_heads: int,
    L: int,
    head_dim: int = 128,
):
    """8 * request-exclusive resident bytes / (2 * layers * heads * L * head_dim)."""
    denominator = 2 * n_layers * n_kv_heads * L * head_dim
    if min(n_layers, n_kv_heads, L, head_dim) < 0:
        raise ValueError("dimensions must be non-negative")
    if denominator <= 0:
        return NA
    return 8.0 * resident_bytes / denominator


def pool_free_rate(free_bytes: int, total_bytes: int):
    """Pool idle fraction, reported separately from fragmentation."""
    if total_bytes <= 0:
        return NA
    return free_bytes / total_bytes


def bf16_kv_bytes(n_layers: int, n_kv_heads: int, L: int, head_dim: int = 128) -> int:
    """Exact storage bytes for K and V BF16 buffers: [n, h, L, d] x 2 (K,V) x 2 bytes."""
    return 2 * n_layers * n_kv_heads * head_dim * L * 2
