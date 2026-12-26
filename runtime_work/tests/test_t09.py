"""T09 CPU tests: request transitions, BlockPool generations, retire ordering and fuzz."""
from __future__ import annotations

import json
import random

import pytest

from runtime_work.kvguard.memory.pool import (
    AllocationError,
    BlockPool,
    DoubleFreeError,
    DoubleReleaseError,
    PoolInvariantError,
    READY,
    RETIRING,
    WRITING,
)
from runtime_work.kvguard.memory.retire import RetireQueue
from runtime_work.kvguard.request import (
    CALIBRATING,
    CANCELLING,
    InvalidTransition,
    PACKED,
    PREFILLING,
    REFRESH_READY,
    REFRESHING,
    RELEASED,
    Request,
    ResourceBusyError,
    SlotInUseError,
    SlotTable,
    StaleSlotError,
    WAITING,
)


class FakeEvent:
    def __init__(self):
        self.done = False

    def complete(self):
        self.done = True

    def query(self):
        return self.done


def test_cpu_request_state_machine_and_slot_table():
    req = Request("r1", P=101, max_new=445, arrival_ns=5)
    assert req.phase == WAITING and req.boundary == 544
    with pytest.raises(InvalidTransition):
        req.transition(PACKED)
    req.admit(slot=0, generation=1, now_ns=10)
    assert req.phase == PREFILLING
    req.complete_prefill(first_token=7, now_ns=11)
    assert (req.phase, req.W, req.emitted, req.next_token) == (CALIBRATING, 0, 1, 7)
    with pytest.raises(InvalidTransition):
        req.mark_refresh_ready()
    for step in range(1, 444):  # 443 appends to boundary 544
        req.append_decode(next_token=100 + step)
    assert req.L == 544 and req.W == 443 and req.phase == REFRESH_READY
    with pytest.raises(InvalidTransition):
        req.append_decode(next_token=1)
    req.start_refresh()
    assert req.phase == REFRESHING
    req.finish_refresh(levels="L")
    assert req.phase == PACKED and req.levels == "L"
    req.append_decode(next_token=999)
    assert req.W == 444 and req.emitted == 445
    with pytest.raises(InvalidTransition, match='output limit'):
        req.append_decode(next_token=1000)

    ev = FakeEvent()
    req.add_pending_event(ev)
    req.finish("eos")
    with pytest.raises(ResourceBusyError):
        req.release_resources()
    req.cancel()  # idempotent no-op after terminal FINISHING
    ev.complete()
    assert req.poll_pending_events() == 0
    req.release_resources()
    assert req.phase == RELEASED

    # cancel from active -> CANCELLING, duplicate cancel idempotent, fail reason retained.
    req2 = Request("r2", P=32, max_new=10)
    req2.admit(1, 1)
    req2.cancel("user")
    assert req2.phase == CANCELLING and req2.final_reason == "user" and req2.cancelled
    req2.cancel("again")
    assert req2.final_reason == "user"
    ev2 = FakeEvent()
    req2.add_pending_event(ev2)
    with pytest.raises(ResourceBusyError):
        req2.release_resources()
    ev2.complete()
    req2.poll_pending_events()
    req2.release_resources()
    assert req2.phase == RELEASED
    req3 = Request("r3", P=32, max_new=1)
    req3.fail("bad")
    assert req3.phase == "FAILED" and req3.final_reason == "bad"
    with pytest.raises(ValueError):
        Request("bad", P=31, max_new=1)
    with pytest.raises(ValueError):
        Request("bad", P=32, max_new=0)

    # Slot cannot be rebound until in-flight events end.
    table = SlotTable(1)
    req4 = Request("r4", P=32, max_new=2)
    gen = table.bind(0, "r4")
    assert gen == 1 and table.occupied() == 1
    with pytest.raises(SlotInUseError):
        table.bind(0, "r5")
    req4.admit(0, gen)
    req4.complete_prefill(1)
    req4.finish("done")
    ev4 = FakeEvent()
    req4.add_pending_event(ev4)
    with pytest.raises(ResourceBusyError):
        table.unbind(0, gen, req4)
    ev4.complete()
    req4.poll_pending_events()
    req4.release_resources()
    table.unbind(0, gen, req4)
    assert table.occupied() == 0
    gen2 = table.bind(0, "r5")
    assert gen2 == 2
    with pytest.raises(StaleSlotError):
        table.unbind(0, gen, req4)


def test_cpu_acceptance_d_cancel_e_reuse_and_old_event():
    pool = BlockPool(1)
    retire = RetireQueue(pool)
    d = pool.allocate_many(1, owner="D")[0]
    pool.set_payload(d, "D")
    ev_d = FakeEvent()
    # D submitted in WRITING then cancelled before completion.
    pool.cancel_writing(d)
    retire.defer(d, [ev_d])
    with pytest.raises(AllocationError):
        pool.allocate_many(1, owner="E")
    assert pool.allocations == 1 and pool.counts()[RETIRING] == 1
    ev_d.complete()
    assert retire.poll() == 1
    e = pool.allocate_many(1, owner="E")[0]
    assert e.id == d.id and e.generation == d.generation + 1
    pool.set_payload(e, "E")
    assert pool.slot_state(e).state == WRITING
    before = (pool.slot_state(e).refcount, set(pool.slot_state(e).owners), pool.get_payload(e))
    # Old D callback arrives after E owns the same slot: stale and no mutation.
    assert retire.deliver_event(d, ev_d) is False
    after = (pool.slot_state(e).refcount, set(pool.slot_state(e).owners), pool.get_payload(e))
    assert after == before == (1, {"E"}, "E")
    assert retire.stale_callbacks == 1
    assert not pool.is_current(d) and pool.is_current(e)
    pool.invariants()


def test_cpu_double_release_double_free_and_batch_atomicity():
    pool = BlockPool(2)
    refs = pool.allocate_many(2, owner="A")
    with pytest.raises(AllocationError):
        pool.allocate_many(1, owner="B")
    assert all(pool.slot_state(r).state == WRITING for r in refs)
    pool.add_ref(refs[0], "B")
    pool.release(refs[0], "A")
    assert pool.slot_state(refs[0]).refcount == 1
    pool.release(refs[0], "B")
    assert pool.slot_state(refs[0]).state == RETIRING
    with pytest.raises(DoubleReleaseError):
        pool.release(refs[0], "B")
    retire = RetireQueue(pool)
    ev = FakeEvent()
    pool._slots[refs[0].id].last_event = ev
    retire.defer(refs[0])
    assert retire.poll() == 0  # last_event still pending
    ev.complete()
    assert retire.poll() == 1
    with pytest.raises(DoubleFreeError):
        pool.reclaim(refs[0])
    # Batch failure leaves no partial allocation and no state change.
    c = pool.allocate_many(1, owner="C")[0]
    before = {s.id: (s.state, s.generation, s.refcount, frozenset(s.owners)) for s in pool._slots}
    with pytest.raises(AllocationError):
        pool.allocate_many(1, owner="D")
    after = {s.id: (s.state, s.generation, s.refcount, frozenset(s.owners)) for s in pool._slots}
    assert after == before
    pool.invariants()


def test_cpu_fuzz_10000_operations_with_shortest_prefix(tmp_path):
    rng = random.Random(20261224)
    pool = BlockPool(4)
    retire = RetireQueue(pool)
    history = []
    live = []  # (ref, [owners], event)
    all_refs = []
    events = []

    def check():
        pool.invariants()

    try:
        for step in range(10000):
            op = rng.randrange(8)
            action = None
            if op == 0:  # allocate 0..2
                k = rng.randrange(0, 3)
                try:
                    refs = pool.allocate_many(k, owner=f"o{step}")
                except AllocationError:
                    assert k > len(pool._free)
                else:
                    for ref in refs:
                        live.append([ref, {f"o{step}"}, None])
                        all_refs.append(ref)
                    action = f"alloc {k}"
            elif op == 1 and live:  # mark ready with optional event
                entry = rng.choice(live)
                if pool.slot_state(entry[0]).state == WRITING:
                    ev = FakeEvent()
                    events.append(ev)
                    entry[2] = ev
                    pool.mark_ready(entry[0], event=ev)
                    action = "ready"
            elif op == 2 and live:  # add ref
                entry = rng.choice(live)
                if pool.slot_state(entry[0]).state in (WRITING, READY):
                    owner = f"o{step}"
                    pool.add_ref(entry[0], owner)
                    entry[1].add(owner)
                    action = "add_ref"
            elif op == 3 and live:  # release one owner
                entry = rng.choice(live)
                state = pool.slot_state(entry[0]).state
                if state in (WRITING, READY) and entry[1]:
                    owner = rng.choice(sorted(entry[1]))
                    pool.release(entry[0], owner)
                    entry[1].remove(owner)
                    action = "release"
                    if not entry[1]:
                        retire.defer(entry[0])
                        live.remove(entry)
            elif op == 4 and live:  # cancel WRITING
                entry = rng.choice(live)
                if pool.slot_state(entry[0]).state == WRITING:
                    pool.cancel_writing(entry[0])
                    entry[1].clear()
                    retire.defer(entry[0])
                    ev = FakeEvent()
                    events.append(ev)
                    # attach a second event-ish via defer list
                    retire._entries[-1]["events"].append(ev)
                    live.remove(entry)
                    action = "cancel"
            elif op == 5 and events:  # complete random event in arbitrary order
                ev = rng.choice(events)
                ev.complete()
                action = "complete"
            elif op == 6:  # poll retire queue
                retire.poll()
                action = "poll"
            elif op == 7 and all_refs:  # stale/old callback delivery
                old = rng.choice(all_refs)
                ev = FakeEvent()
                ev.complete()
                retire.deliver_event(old, ev)
                action = "old_callback"
            history.append({"step": step, "op": op, "action": action})
            check()
    except Exception as exc:  # save shortest known failing prefix
        (tmp_path / "fuzz_failure.json").write_text(
            json.dumps({"error": repr(exc), "history": history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise
    assert len(history) == 10000
    assert not (tmp_path / "fuzz_failure.json").exists()
    # Drain remaining events and verify all blocks return to a consistent state.
    for ev in events:
        ev.complete()
    for entry in list(live):
        while entry[1]:
            owner = sorted(entry[1])[0]
            pool.release(entry[0], owner)
            entry[1].remove(owner)
        retire.defer(entry[0])
    retire.poll()
    pool.invariants()
    assert pool.counts()["FREE"] + pool.counts()["WRITING"] + pool.counts()["READY"] == 4
