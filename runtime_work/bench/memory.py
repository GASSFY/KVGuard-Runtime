"""T03 memory accounting CLI and device-level snapshots."""
from __future__ import annotations

import argparse
import json

from runtime_work.kvguard.accounting import (
    Ledger,
    bf16_kv_bytes,
    request_amortized_bits,
    sealed_page_bits,
    tensor_storage_id,
)

__all__ = [
    "cuda_memory_snapshot",
    "demo_ledger",
    "format_report",
    "main",
    "register_mixed_stream",
    "register_refresh_cache",
]


def _add_tensor(
    ledger: Ledger,
    tensor,
    *,
    owner: str,
    kind: str,
    phase: str,
    device: str,
    logical_bytes: int | None = None,
    valid_bytes: int | None = None,
    capacity_bytes: int | None = None,
    generation: int = 0,
):
    if tensor is None:
        return None
    numel_bytes = tensor.numel() * tensor.element_size()
    storage_bytes = tensor.untyped_storage().nbytes()
    return ledger.add(
        owner=owner,
        kind=kind,
        storage_id=tensor_storage_id(tensor, generation),
        logical_bytes=numel_bytes if logical_bytes is None else logical_bytes,
        storage_bytes=storage_bytes,
        valid_bytes=numel_bytes if valid_bytes is None else valid_bytes,
        capacity_bytes=0 if capacity_bytes is None else capacity_bytes,
        phase=phase,
        device=device,
    )


def register_mixed_stream(ledger: Ledger, stream, *, owner: str, device: str | None = None):
    """Register all MixedStream tensors, splitting km/vm lo+scale and k/v sink+tail views."""
    if device is None:
        first = stream.k
        device = str(first.device).split(":")[0] if hasattr(first, "device") else "cpu"
    # Main page payloads.
    _add_tensor(ledger, stream.kc, owner=owner, kind="kc", phase="resident", device=device,
                capacity_bytes=stream.kc.untyped_storage().nbytes())
    _add_tensor(ledger, stream.vc, owner=owner, kind="vc", phase="resident", device=device,
                capacity_bytes=stream.vc.untyped_storage().nbytes())
    # km/vm stack lo and scale in one storage: split logical/capacity half-half on same storage.
    for name, tensor in (("km", stream.km), ("vm", stream.vm)):
        total = tensor.numel() * tensor.element_size()
        storage = tensor.untyped_storage().nbytes()
        for suffix in ("lo", "scale"):
            ledger.add(
                owner=owner,
                kind=f"{name}_{suffix}",
                storage_id=tensor_storage_id(tensor),
                logical_bytes=total // 2,
                storage_bytes=storage,
                valid_bytes=total // 2,
                capacity_bytes=storage // 2,
                phase="resident",
                device=device,
            )
    for name in ("vb", "vo"):
        tensor = getattr(stream, name)
        _add_tensor(ledger, tensor, owner=owner, kind=name, phase="resident", device=device,
                    capacity_bytes=tensor.numel() * tensor.element_size())
    # k/v buffers hold 32 sink + 128 tail tokens; split as two views of the same storage.
    for name in ("k", "v"):
        tensor = getattr(stream, name)
        n, h, tokens, d = tensor.shape
        total = tensor.numel() * tensor.element_size()
        sink_bytes = n * h * 32 * d * tensor.element_size()
        tail_bytes = total - sink_bytes
        storage = tensor.untyped_storage().nbytes()
        for kind, logical in ((f"{name}_sink", sink_bytes), (f"{name}_tail", tail_bytes)):
            ledger.add(
                owner=owner,
                kind=kind,
                storage_id=tensor_storage_id(tensor),
                logical_bytes=logical,
                storage_bytes=storage,
                valid_bytes=logical,
                capacity_bytes=logical,
                phase="resident",
                device=device,
            )
    for name in ("kb", "ko"):
        tensor = getattr(stream, name)
        _add_tensor(ledger, tensor, owner=owner, kind=name, phase="shared", device=device)
    for name in ("order", "inverse", "weights", "norms"):
        tensor = getattr(stream, name, None)
        if tensor is not None:
            _add_tensor(ledger, tensor, owner=f"shared:{name}", kind=name,
                        phase="shared", device=device)
    return ledger


def register_refresh_cache(ledger: Ledger, cache, *, owner: str, device: str | None = None):
    """Register the packed cache plus begin() staging (keys/q) missed by RefreshCache.nbytes."""
    register_mixed_stream(ledger, cache.s, owner=owner, device=device)
    if device is None:
        first = cache.s.k
        device = str(first.device).split(":")[0] if hasattr(first, "device") else "cpu"
    for name in ("ptr", "keys", "q"):
        tensor = getattr(cache, name, None)
        if tensor is not None:
            _add_tensor(ledger, tensor, owner=owner, kind=f"refresh_{name}",
                        phase="staging" if name in ("keys", "q") else "resident", device=device)
    levels = getattr(cache, "levels", None)
    if levels is not None:
        import numpy as np

        raw = np.ascontiguousarray(levels)
        ledger.add(
            owner=owner,
            kind="refresh_levels",
            storage_id=f"levels:{id(cache)}",
            logical_bytes=raw.nbytes,
            storage_bytes=raw.nbytes,
            valid_bytes=raw.nbytes,
            capacity_bytes=0,
            phase="shared",
            device=device,
        )
    return ledger


def cuda_memory_snapshot(reset_peak: bool = False) -> dict:
    """Return device-level torch allocator readings; never mixed into ledger bytes."""
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    out = {
        "available": True,
        "device": torch.cuda.current_device(),
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    return out


def demo_ledger() -> dict:
    """CPU fake-storage demo mirroring T03 acceptance cases and hand calculation."""
    ledger = Ledger()
    # One pool storage with two active block views; capacity counted once.
    pool_id = "0x1000@g0"
    ledger.add(owner="req:demo", kind="vc_view_layers", storage_id=pool_id,
               logical_bytes=4_000_000, storage_bytes=8_000_000, valid_bytes=0,
               capacity_bytes=0, phase="resident")
    ledger.add(owner="req:demo", kind="vc_active_pages", storage_id=pool_id,
               logical_bytes=3_000_000, storage_bytes=8_000_000, valid_bytes=3_000_000,
               capacity_bytes=4_000_000, phase="resident")
    # A clone is a separate storage and must be counted again.
    ledger.add(owner="req:demo", kind="km_clone", storage_id="0x2000@g0",
               logical_bytes=1_000_000, storage_bytes=1_000_000, valid_bytes=1_000_000,
               capacity_bytes=1_000_000, phase="resident")
    # Shared constants/models are listed once even when referenced twice.
    for _ in range(2):
        ledger.add(owner="shared:const", kind="norms", storage_id="0x3000@g0",
                   logical_bytes=512_000, storage_bytes=512_000, valid_bytes=512_000,
                   capacity_bytes=0, phase="shared")
    ledger.add(owner="model:weights", kind="bf16_weight", storage_id="0x4000@g0",
               logical_bytes=16_000_000_000, storage_bytes=16_000_000_000,
               valid_bytes=16_000_000_000, capacity_bytes=0, phase="model")
    ledger.add(owner="req:demo", kind="workspace_p_l_out", storage_id="0x5000@g0",
               logical_bytes=2_000_000, storage_bytes=2_000_000, valid_bytes=2_000_000,
               capacity_bytes=0, phase="workspace")

    bf16 = bf16_kv_bytes(32, 8, 32800 + 2048)
    return {
        "ledger": ledger.summary(),
        "bf16_kv_bytes": bf16,
        "bf16_kv_mib": bf16 / 2**20,
        "bf16_request_bits": request_amortized_bits(bf16, 32, 8, 32800 + 2048),
        "sealed_page_bits_example": sealed_page_bits(1536, 128 * 128, 128 * 128),
        "n/a_when_zero": {
            "sealed": sealed_page_bits(0, 0, 0),
            "request": request_amortized_bits(0, 32, 8, 0),
            "fragmentation": Ledger().internal_fragmentation(),
        },
    }


def format_report(data: dict) -> str:
    lines = []
    ledger = data["ledger"]
    lines.append("| 指标 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| unique_allocated_bytes | {ledger['unique_allocated_bytes']} |")
    lines.append(f"| valid_payload_bytes | {ledger['valid_payload_bytes']} |")
    lines.append(f"| by_category_bytes | {json.dumps(ledger['by_category_bytes'], ensure_ascii=False)} |")
    lines.append(f"| internal_fragmentation | {ledger['internal_fragmentation']} |")
    lines.append(f"| bf16_kv_bytes | {data['bf16_kv_bytes']} |")
    lines.append(f"| bf16_kv_mib | {data['bf16_kv_mib']:.3f} |")
    lines.append(f"| bf16_request_bits | {data['bf16_request_bits']:.3f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="also print device-level snapshot")
    parser.add_argument("--reset-peak", action="store_true")
    args = parser.parse_args(argv)
    data = demo_ledger()
    if args.cuda:
        data["device_memory"] = cuda_memory_snapshot(reset_peak=args.reset_peak)
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
