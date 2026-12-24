"""T10 CPU/GPU tests: per-pool page table, orderings, A/B isolation and atomic publish."""
from __future__ import annotations

import random

import pytest

from runtime_work.kvguard.kernels.paged import masked_page_addresses
from runtime_work.kvguard.memory.device_pool import (
    FixedSpecPool,
    PoolSpec,
    seal_pages_atomic,
)
from runtime_work.kvguard.memory.pool import AllocationError
from runtime_work.kvguard.memory.retire import RetireQueue


class FakeEvent:
    def __init__(self):
        self.done = False

    def complete(self):
        self.done = True

    def query(self):
        return self.done


SPEC = PoolSpec(name="vc", shape_per_page=(4,), dtype="int32")


def _reorder_free(pool, order):
    """Create an arbitrary free-queue order to model sequential/reverse/hole allocation."""
    refs = pool.blocks.allocate_many(pool.blocks.capacity, owner="setup")
    for pid in order:
        pool.blocks.cancel_writing(refs[pid])
        pool.blocks.reclaim(refs[pid])


def _fixture(mode: str, seed: int = 3):
    torch = pytest.importorskip("torch")
    cap, max_slots, n_layers, max_pages = 8, 2, 2, 3
    pool = FixedSpecPool(SPEC, cap, max_slots, n_layers, max_pages, device="cpu")
    if mode == "sequential":
        order = list(range(cap))
    elif mode == "reverse":
        order = list(reversed(range(cap)))
    else:
        rng = random.Random(seed)
        order = list(range(cap))
        rng.shuffle(order)
    _reorder_free(pool, order)
    return pool


def test_cpu_page_table_orderings_and_ab_isolation():
    torch = pytest.importorskip("torch")
    expected = {}
    for slot in (0, 1):
        for layer in (0, 1):
            for page in (0, 1):
                expected[(slot, layer, page)] = torch.tensor(
                    [slot * 100 + layer * 10 + page, slot, layer, page], dtype=torch.int32
                )
    for mode in ("sequential", "reverse", "random"):
        pool = _fixture(mode)
        planned = []
        for slot in (0, 1):
            for layer in (0, 1):
                for page in (0, 1):
                    planned.append((slot, layer, page))
        # Interleave A/B writes.
        ordered = []
        for k in range(4):
            ordered.append(planned[k])
            ordered.append(planned[4 + k])
        for slot, layer, page in ordered:
            pool.seal(slot, layer, page, expected[(slot, layer, page)])
        # Tail logical page 2 never enters the table.
        assert pool.table.lookup(0, 0, 2) == (-1, 0)
        assert pool.table.lookup(1, 1, 2) == (-1, 0)
        pids = []
        for slot, layer, page in reversed(planned):  # out-of-order reads
            got = pool.read_page(slot, layer, page)
            assert torch.equal(got, expected[(slot, layer, page)]), (mode, slot, layer, page)
            pid, gen = pool.lookup(slot, layer, page)
            assert pid >= 0 and gen >= 1
            pids.append(pid)
        assert len(set(pids)) == len(pids) == 8
        # Same logical page number in A and B has distinct physical pages and payloads.
        assert pool.lookup(0, 0, 0)[0] != pool.lookup(1, 0, 0)[0]
        if mode == "sequential":
            assert pids[-1] == 0 and pids[0] == 7  # read reversed -> last written pid 7 read first
        if mode == "reverse":
            assert max(pids) - min(pids) >= 7
        pool.blocks.invariants()
        pool.table.device_ids.shape == (2, 2, 3)
        assert int((pool.table.ids == -1).sum()) == 2 * 2 * 1 + 0  # only tail pages unassigned
        # Recycle A's (0,0,0) page, reuse the physical slot for B's tail page 2.
        retire = RetireQueue(pool.blocks)
        old_ref = pool.release_page(0, 0, 0, retire_queue=retire)
        assert pool.table.lookup(0, 0, 0) == (-1, 0)
        ev = FakeEvent()
        old_ref_slot = pool.blocks._slots[old_ref.id]
        old_ref_slot.last_event = ev
        ev.complete()
        assert retire.poll() == 1
        new_data = torch.tensor([900, 1, 2, 3], dtype=torch.int32)
        pool.seal(1, 1, 2, new_data)
        new_pid, new_gen = pool.lookup(1, 1, 2)
        assert new_pid == old_ref.id and new_gen == old_ref.generation + 1
        assert torch.equal(pool.read_page(1, 1, 2), new_data)
        with pytest.raises(KeyError):
            pool.read_page(0, 0, 0)
        # Old ref/callback cannot touch new page.
        assert pool.lookup(0, 0, 0) == (-1, 0)
        assert torch.equal(pool.read_page(1, 1, 2), new_data)
        pool.blocks.invariants()


def test_cpu_atomic_reserve_rollback_and_masked_addresses():
    torch = pytest.importorskip("torch")
    pool1 = FixedSpecPool(SPEC, 1, 1, 1, 2, device="cpu")
    data1 = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    data_ok = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    # Two targets on the same single-capacity pool: second reserve fails -> first rolled back.
    with pytest.raises(AllocationError):
        seal_pages_atomic([
            (pool1, 0, 0, 0, data1),
            (pool1, 0, 0, 1, data_ok),
        ])
    assert pool1.pending_count() == 0
    assert pool1.table.lookup(0, 0, 0) == (-1, 0)
    assert pool1.table.lookup(0, 0, 1) == (-1, 0)
    assert pool1.blocks.counts()["FREE"] == 1
    # Successful atomic publish.
    refs = seal_pages_atomic([(pool1, 0, 0, 1, data_ok)])
    assert len(refs) == 1
    assert torch.equal(pool1.read_page(0, 0, 1), data_ok)
    assert pool1.blocks.counts()["READY"] == 1

    ids = torch.tensor([-1, 2, -1, 0], dtype=torch.int32)
    addresses, valid = masked_page_addresses(ids, stride_words=100, word_offset=7)
    assert valid.tolist() == [False, True, False, True]
    assert addresses.tolist() == [0, 207, 0, 7]
    assert (addresses[valid] >= 0).all()
    # No negative index ever reaches a buffer lookup; capacity bound is exact.
    buffer = torch.zeros(4 * 100, dtype=torch.int32)
    for idx in addresses[valid].tolist():
        assert 0 <= idx < buffer.numel()
    with pytest.raises(ValueError):
        masked_page_addresses(ids, stride_words=0)


def test_gpu_stable_device_table_and_masked_read():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pool = FixedSpecPool(SPEC, 3, 2, 2, 2, device="cuda")
    ptr = pool.table.device_pointer()
    for page in range(2):
        data = torch.tensor([page, page + 1, page + 2, page + 3], dtype=torch.int32)
        pool.seal(0, 0, page, data)
    assert pool.table.device_pointer() == ptr
    assert pool.table.device_ids.dtype == torch.int32
    assert pool.table.device_ids.is_cuda
    ids = pool.table.device_ids[0, 0]
    assert ids.tolist() == [int(pool.lookup(0, 0, 0)[0]), int(pool.lookup(0, 0, 1)[0])]
    addresses, valid = masked_page_addresses(
        torch.tensor([-1, ids[0].item(), -1, ids[1].item()], device="cuda"), stride_words=4
    )
    assert valid.tolist() == [False, True, False, True]
    assert addresses[valid].tolist() == [ids[0].item() * 4, ids[1].item() * 4]
    assert torch.equal(pool.read_page(0, 0, 1).cpu(),
                       torch.tensor([1, 2, 3, 4], dtype=torch.int32))
