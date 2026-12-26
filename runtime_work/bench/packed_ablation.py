"""Paired local GPU scheduling experiments. Timings include host dispatch."""
import json
import statistics
import time
import torch

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.packed_budget import budgets
from runtime_work.kvguard.scheduler import make_planner
from runtime_work.kvguard.tiny_packed import PackedExecutor, PackedModel


@torch.inference_mode()
def trial(name, stress=0):
    model = PackedModel(pages=32, strict=False, prefill_chunk=128)
    pool = model.pool
    admission, demand = budgets(model, 64<<20)
    planner = make_planner("aware" if name=="profiled" else name, admission=admission,
                           costs=model.costs if name=="profiled" else None)
    engine = Engine(PackedExecutor(model), scheduler=planner, demand_fn=demand,
                    max_slots=4, max_active_requests=4)
    model.engine = engine
    workload = [(287,396,None),(159,403,None),(160,29,None),(416,57,None)]
    if stress:
        workload = [(32+(97*i)%480, 12+i%11, 3 if i%3==0 else None)
                    for i in range(stress)]
        workload.append((4352,2,None))  # cannot fit, even alone
    for i,(p,n,cancel) in enumerate(workload):
        engine.add(str(i),prompt_fixture="cyclic",prompt_len=p,max_new=n,
                   arrival_ns=0,cancel_trigger=cancel)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    peak = stage = 0
    gaps, last, first = [], {}, {}
    start = time.perf_counter_ns()
    for tick in range(5000):
        engine.tick(now_ns=tick,budget={"max_actions":2,"token_budget":512})
        now = time.perf_counter_ns()
        stage = max(stage,admission.pools["stage"].used)
        peak = max(peak, admission.pools["stage"].used+admission.workspace_used)
        for rid,r in engine.requests.items():
            if r.emitted > last.get(rid,(0,0))[0]:
                if rid in last:
                    gaps.append(now-last[rid][1])
                else:
                    first[rid] = now-start
                last[rid] = (r.emitted,now)
        if not engine._has_unfinished():
            break
    else:
        raise RuntimeError("no progress")
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns()-start
    pool.reap()
    assert sorted(pool.free)==list(range(pool.capacity)) and not pool.retired
    assert not model.caches and not model.partial and not engine.reservations
    assert not admission.workspace_used and not any(p.used for p in admission.pools.values())
    trajectory = []
    for rid,r in engine.requests.items():
        p,n,cancel = workload[int(rid)]
        if p==4352:
            assert admission.rejected[rid]=="too_large" and not r.emitted
        elif cancel:
            assert r.cancelled and r.emitted==cancel, (rid,r.final_reason,r.emitted)
        else:
            assert r.final_reason=="max_new" and r.emitted==n, (rid,r.final_reason)
        trajectory.append((tuple(getattr(r,"outputs",[])),
                           None if r.levels is None else r.levels.tobytes()))
    return trajectory, dict(policy=name,requests=len(workload),rounds=tick+1,
        tokens=sum(len(x[0]) for x in trajectory),wall_ms=elapsed/1e6,
        median_ttft_ms=statistics.median(first.values())/1e6,
        p95_gap_ms=sorted(gaps)[int(.95*(len(gaps)-1))]/1e6,
        pool_bytes=pool.bytes(),peak_stage_reserved=stage,estimated_extra_peak=peak,
        measured_extra_peak=torch.cuda.max_memory_allocated()-baseline,
        max_batch=max(map(len,model.batches)),free_pages=len(pool.free),
        dispatch_ns={str(k):v for k,v in model.costs.ns.items()})


def run():
    reference,_ = trial("aware")
    rows = []
    policies = ("fifo","token_budget","aware","profiled")
    for policy in policies:
        assert trial(policy)[0] == reference
    for policy in policies*3:
        trace,row = trial(policy)
        assert trace==reference, policy
        assert row["estimated_extra_peak"]>=row["measured_extra_peak"]
        rows.append(row)
    _,stress = trial("profiled",96)
    return dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                paired=rows,stress=stress)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
