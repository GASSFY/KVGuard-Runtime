"""Forced refresh collision. A correctness scenario, not wall-clock service load."""
import json
import torch

from runtime_work.bench.collision import LockstepPlanner
from runtime_work.kvguard.admission import MemoryAdmission, PoolBudget, RequestDemand
from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.tiny_packed import PackedExecutor, PackedModel


@torch.inference_mode()
def run():
    model = PackedModel(pages=48, strict=False, prefill_chunk=512)
    page_bytes = model.pool.bytes() // model.pool.capacity
    admission = MemoryAdmission({"kv": PoolBudget("kv", model.pool.bytes())})
    engine = Engine(PackedExecutor(model), scheduler=LockstepPlanner(admission=admission),
                    demand_fn=lambda r: RequestDemand(
                        {"kv": ((r.P + r.max_new - 1 - 32)//128)*page_bytes}))
    model.engine = engine
    engine.add("A", prompt_fixture="cyclic", prompt_len=2080, max_new=540, arrival_ns=0)
    now = 0
    # B enters on the tick that commits the 127th append for A.
    while now < 200:
        engine.tick(now_ns=now)
        now += 1
        if engine.requests["A"].W == 126:
            break
    engine.add("B", prompt_fixture="cyclic", prompt_len=2207, max_new=420, arrival_ns=now)
    while now < 700:
        engine.tick(now_ns=now)
        now += 1
        a,b = engine.requests["A"],engine.requests["B"]
        if a.L == b.L == 2592:
            break
    assert a.W == 512 and b.W == 385
    assert {a.phase,b.phase} == {"REFRESH_READY","REFRESHING"}
    states = {r.request_id: [r.L,r.W,r.phase] for r in (a,b)}
    engine.add("C",prompt_fixture="cyclic",prompt_len=160,max_new=12,arrival_ns=now)
    engine.drain()
    torch.cuda.synchronize()
    model.pool.reap()
    assert not engine.reservations and len(model.pool.free)==48
    assert all(r.final_reason=="max_new" for r in engine.requests.values())
    assert a.levels is not None and b.levels is not None
    return dict(boundary=states, released_pages=len(model.pool.free),
                outputs={r.request_id:r.emitted for r in engine.requests.values()},
                peak_batch=max(map(len,model.batches)))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
