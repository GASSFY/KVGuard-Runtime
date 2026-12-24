"""T03 CPU/GPU memory accounting tests."""
from __future__ import annotations

import pytest

from runtime_work.kvguard.accounting import (
    Ledger,
    NA,
    bf16_kv_bytes,
    make_storage_id,
    pool_free_rate,
    request_amortized_bits,
    sealed_page_bits,
    tensor_storage_id,
)


def test_cpu_views_clone_shared_and_generation():
    ledger = Ledger()
    pool = make_storage_id(0x1000, 0)
    # One storage, two views: capacity counted once, active usage kept in valid bytes.
    ledger.add(owner="req:a", kind="vc_pool_view", storage_id=pool, logical_bytes=1000,
               storage_bytes=4096, valid_bytes=0, capacity_bytes=0, phase="resident")
    ledger.add(owner="req:a", kind="vc_active_view", storage_id=pool, logical_bytes=600,
               storage_bytes=4096, valid_bytes=600, capacity_bytes=1024, phase="resident")
    # Clone has a new storage identity and is counted separately.
    ledger.add(owner="req:a", kind="km_clone", storage_id=make_storage_id(0x2000, 0),
               logical_bytes=512, storage_bytes=512, valid_bytes=512, capacity_bytes=512,
               phase="resident")
    # Two references to one shared tensor are counted once.
    for _ in range(2):
        ledger.add(owner="shared:const", kind="order_inverse_weights",
                   storage_id=make_storage_id(0x3000, 0), logical_bytes=256,
                   storage_bytes=256, valid_bytes=256, phase="shared")
    ledger.add(owner="req:a", kind="workspace_p_l_out", storage_id=make_storage_id(0x4000, 0),
               logical_bytes=300, storage_bytes=300, valid_bytes=300, phase="workspace")
    ledger.add(owner="model:weights", kind="bf16_weight", storage_id=make_storage_id(0x5000, 0),
               logical_bytes=1024, storage_bytes=1024, valid_bytes=1024, phase="model")

    summary = ledger.summary()
    assert summary["unique_storages"] == 5
    assert summary["unique_allocated_bytes"] == 4096 + 512 + 256 + 300 + 1024
    assert summary["by_category_bytes"] == {
        "cache": 4096 + 512,
        "workspace": 300,
        "shared": 256,
        "model": 1024,
    }
    assert summary["valid_payload_bytes"] == 0 + 600 + 512 + 256 + 256 + 300 + 1024
    assert summary["internal_fragmentation"] == pytest.approx(1 - (600 + 512) / (1024 + 512))

    # Same address after free brings a new generation: separate storage, never merged.
    generation_two = make_storage_id(0x1000, 1)
    ledger.add(owner="req:b", kind="vc_active_view", storage_id=generation_two,
               logical_bytes=800, storage_bytes=4096, valid_bytes=800,
               capacity_bytes=1024, phase="resident")
    assert ledger.unique_allocated_bytes() == 4096 + 512 + 256 + 300 + 1024 + 4096
    # Reusing a storage id with conflicting storage_bytes is rejected.
    with pytest.raises(ValueError):
        ledger.add(owner="req:b", kind="bad", storage_id=pool, logical_bytes=10,
                   storage_bytes=9999, valid_bytes=10, capacity_bytes=10)


def test_cpu_zero_pages_half_page_padding_and_formulas():
    empty = Ledger()
    empty.add(owner="req:empty", kind="vc_pool", storage_id="pool", logical_bytes=0,
              storage_bytes=4096, valid_bytes=0, capacity_bytes=0, phase="resident")
    s = empty.summary()
    assert s["valid_payload_bytes"] == 0
    assert s["internal_fragmentation"] == NA
    assert empty.padding_bytes() == 0
    assert sealed_page_bits(0, 0, 0) == NA
    assert request_amortized_bits(0, 32, 8, 0) == NA
    assert pool_free_rate(4096, 0) == NA
    assert pool_free_rate(1024, 4096) == pytest.approx(0.25)

    # Last half page: 32 valid tokens in a 128-token page slot of K bytes.
    half = Ledger()
    page_bytes = 128 * 8 * 128 * 2  # 128 tokens, 8 heads, d=128, 2 bytes
    valid_k = 32 * 8 * 128 * 2
    half.add(owner="req:half", kind="k_tail_slot", storage_id="slot@0",
             logical_bytes=page_bytes, storage_bytes=page_bytes, valid_bytes=valid_k,
             capacity_bytes=page_bytes, phase="resident")
    assert half.internal_fragmentation() == pytest.approx(1 - valid_k / page_bytes)
    # K+V valid bytes over real L give the dense BF16 amortized 16 bits/element.
    assert request_amortized_bits(2 * valid_k, 1, 8, 32) == pytest.approx(16.0)

    # Different per-layer K widths padded to a shared maximum width.
    pad = Ledger()
    max_width = 1024  # bytes per page slot
    layer_bits = [1000, 800, 640]
    arena_bytes = sum(max_width for _ in layer_bits)
    for i, width in enumerate(layer_bits):
        pad.add(owner="req:k", kind=f"kc_layer{i}", storage_id=f"arena_widths@g0",
                logical_bytes=width, storage_bytes=arena_bytes, valid_bytes=width,
                capacity_bytes=max_width, phase="resident")
    ps = pad.summary()
    assert ps["unique_allocated_bytes"] == arena_bytes
    assert pad.padding_bytes() == sum(max_width - w for w in layer_bits)
    assert ps["internal_fragmentation"] == pytest.approx(
        1 - sum(layer_bits) / (max_width * len(layer_bits))
    )
    assert sealed_page_bits(1536, 128 * 128, 128 * 128) == pytest.approx(0.375)
    assert sealed_page_bits(1536, 0, 128 * 128) == pytest.approx(0.75)


def test_cpu_hand_calculation_4356_mib():
    bytes_kv = bf16_kv_bytes(32, 8, 32800 + 2048)
    assert bytes_kv == 4_567_597_056
    assert bytes_kv / 2**20 == 4356.0
    assert request_amortized_bits(bytes_kv, 32, 8, 32800 + 2048) == pytest.approx(16.0)


def test_cpu_register_mixed_stream_and_refresh_staging():
    from types import SimpleNamespace
    from unittest.mock import patch

    from cot_kvguard.kernels import mixed_stream as ms
    from runtime_work.bench.memory import register_mixed_stream, register_refresh_cache

    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    n, h, pages = 2, 2, 3
    levels = torch.randint(0, 3, (n, h, 128)).numpy()
    norms = torch.rand(n, h, 128)

    def cpu_factory(fn):
        return lambda *a, **kw: fn(*a, **dict(kw, device="cpu"))

    with patch.object(torch.Tensor, "cuda", lambda x: x), \
         patch.object(torch, "empty", cpu_factory(torch.empty)), \
         patch.object(torch, "as_tensor", cpu_factory(torch.as_tensor)):
        stream = ms.MixedStream(levels, norms, pages)
    ledger = Ledger()
    register_mixed_stream(ledger, stream, owner="req:fixture", device="cpu")
    kinds = {e.kind for e in ledger.entries}
    for required in ("kc", "vc", "km_lo", "km_scale", "vm_lo", "vm_scale",
                     "vb", "vo", "k_sink", "k_tail", "v_sink", "v_tail",
                     "kb", "ko", "order", "inverse", "weights", "norms"):
        assert required in kinds
    # Unique storage bytes matches the actual unique tensor storages, never double-counted.
    tensors = [stream.kc, stream.vc, stream.km, stream.vm, stream.vb, stream.vo,
               stream.k, stream.v, stream.kb, stream.ko]
    expected = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in tensors}.values())
    shared = [stream.order, stream.inverse, stream.weights, stream.norms]
    expected += sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                     for t in shared}.values())
    assert ledger.unique_allocated_bytes() == expected

    # RefreshCache staging keys/q are counted even though nbytes() only reports s + ptr.
    fake = SimpleNamespace(s=stream, ptr=stream.k.new_empty(1, dtype=torch.long),
                           keys=torch.empty(2, 2, 544, 128, dtype=torch.bfloat16),
                           q=torch.empty(2, 2, 128, dtype=torch.float32))
    total = Ledger()
    register_refresh_cache(total, fake, owner="req:fixture", device="cpu")
    summary = total.summary()
    assert summary["by_category_bytes"]["cache"] >= expected
    assert any(e.kind == "refresh_keys" and e.phase == "staging" for e in total.entries)
    assert summary["unique_allocated_bytes"] >= expected + fake.keys.nbytes + fake.q.nbytes
    old_nbytes = sum(x.nbytes for x in vars(stream).values() if isinstance(x, torch.Tensor))
    old_nbytes += fake.ptr.nbytes
    assert summary["unique_allocated_bytes"] > old_nbytes


def test_gpu_tensor_storage_accounting():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from runtime_work.bench.memory import cuda_memory_snapshot

    torch.cuda.empty_cache()
    base = torch.empty(1024, dtype=torch.float32, device="cuda")
    view = base[:256]
    clone = base.clone()
    assert tensor_storage_id(base) == tensor_storage_id(view)
    assert tensor_storage_id(base) != tensor_storage_id(clone)

    ledger = Ledger()
    base_storage = base.untyped_storage().nbytes()
    clone_storage = clone.untyped_storage().nbytes()
    ledger.add(owner="req:gpu", kind="base_view", storage_id=tensor_storage_id(base),
               logical_bytes=base.nbytes, storage_bytes=base_storage,
               valid_bytes=base.nbytes, capacity_bytes=base_storage, phase="resident",
               device="cuda")
    ledger.add(owner="req:gpu", kind="slice_view", storage_id=tensor_storage_id(view),
               logical_bytes=view.nbytes, storage_bytes=base_storage,
               valid_bytes=view.nbytes, capacity_bytes=0, phase="resident", device="cuda")
    ledger.add(owner="req:gpu", kind="clone", storage_id=tensor_storage_id(clone),
               logical_bytes=clone.nbytes, storage_bytes=clone_storage,
               valid_bytes=clone.nbytes, capacity_bytes=clone_storage, phase="resident",
               device="cuda")
    summary = ledger.summary()
    assert summary["unique_allocated_bytes"] == base_storage + clone_storage
    assert summary["unique_allocated_bytes"] == 2 * base.nbytes
    device = cuda_memory_snapshot()
    assert device["available"] is True
    assert device["allocated_bytes"] >= summary["unique_allocated_bytes"]
    assert device["reserved_bytes"] >= device["allocated_bytes"]
