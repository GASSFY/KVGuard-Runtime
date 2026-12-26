import pytest

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.executor import FakeExecutor, GPUExecutor
from runtime_work.kvguard.scheduler import TokenBudgetPlanner, FIFOPlanner
from runtime_work.kvguard.admission import MemoryAdmission, PoolBudget, RequestDemand
from runtime_work.bench.collision import summarize_engine


def test_cpu_atomic_prefill_and_metrics():
    engine = Engine(FakeExecutor(), scheduler=TokenBudgetPlanner())
    rows = [{"rid": "big", "arrival_ns": 0}, {"rid": "small", "arrival_ns": 0}]
    for row, p in zip(rows, (8224, 160)):
        engine.add(row["rid"], prompt_fixture="x", prompt_len=p, max_new=3, arrival_ns=0)
    engine.drain(budget={"token_budget": 4096})
    assert engine.requests["big"].final_reason == "prefill_exceeds_token_budget"
    report = summarize_engine(engine, rows, ttft_slo_ns=0)
    assert report["failures"] == 1 and report["unfinished"] == 0
    assert report["short_ttft_ns"] == 4 and report["long_completion_ns"] is None
    assert report["goodput_req_per_s"] == 0


def test_cpu_memory_admission_and_release():
    adm = MemoryAdmission({"k": PoolBudget("k", 32)}, workspace_total=4, max_wait_rounds=100)
    e = Engine(FakeExecutor(), scheduler=FIFOPlanner(admission=adm),
               demand_fn=lambda r: RequestDemand({"k": r.P}, 4))
    for rid, p in (("A", 32), ("B", 32), ("C", 33)):
        e.add(rid, prompt_fixture="x", prompt_len=p, max_new=3, arrival_ns=0)
    e.tick(now_ns=0)
    assert e.requests["B"].phase == "WAITING"
    assert adm.workspace_free == 0 and adm.pools["k"].free_now == 0
    e.drain()
    assert e.requests["C"].final_reason == "too_large"
    assert e.requests["B"].emitted == 3
    assert adm.workspace_free == 4 and adm.pools["k"].free_now == 32


def test_cpu_no_fake_token_fallback():
    e = Engine(GPUExecutor(lambda action: {}))
    e.add("A", prompt_fixture="x", prompt_len=32, max_new=2, arrival_ns=0)
    e.drain()
    assert e.requests["A"].final_reason == "missing_model_token"
    assert not e.request_outputs("A")


@pytest.mark.parametrize("p", [101, 2080, 2207])
def test_cpu_refresh_replay(p):
    import numpy as np
    import torch
    from runtime_work.tests.reference import build_reference
    from runtime_work.kvguard.replay_cache import ReplayCache
    from runtime_work.kvguard.policy import policy_from_tensor

    ref = build_reference(p)
    policy = policy_from_tensor(ref["prior"])
    cache = ReplayCache(policy, ref["prior"], ref["norms"], ref["source_queries"],
                        ref["source_keys"], ref["source_values"])

    def step(action):
        if action.kind == "PREFILL":
            return {"token": 1, "q_stats": cache.prefill()}
        if action.kind == "DECODE":
            cache.append()
            return {"token": 1}
        if action.kind == "REFRESH_GROUP":
            assert torch.equal(cache.keys, ref["source_keys"])
            with pytest.raises(RuntimeError):
                cache.append()
            return {"levels": cache.refresh()}
        return {}

    engine = Engine(GPUExecutor(step))
    engine.add("R", prompt_fixture="fixed", prompt_len=p,
               max_new=ref["boundary"] + 257 - p + 1, arrival_ns=0)
    engine.drain()
    request = engine.requests["R"]
    assert request.final_reason == "max_new"
    np.testing.assert_array_equal(request.levels, ref["levels"])
    assert torch.equal(request.q_stats, ref["q_abs"])
    assert torch.equal(cache.keys, ref["final_keys"])
    assert torch.equal(cache.values, ref["final_values"])
    with pytest.raises(ValueError, match="prior tensor"):
        policy.levels_from_cache(cache.q_stats, cache.keys, ref["prior"] + 1)


def test_cpu_tiny_request_isolation():
    from runtime_work.bench.tiny_decode import run
    events, both = run()
    assert [e[2:4] for e in events if e[1] == "refresh"] == [[544, 385], [672, 512]]
    for i, p in enumerate((159, 160)):
        _, alone = run(prompts=(p,))
        assert both[str(i)] == alone["0"]


def test_cpu_slo_single_output_does_not_inherit_previous_latency():
    from runtime_work.bench.summary import compute_metrics
    rows = [{"arrival_ns": 0, "event_times_ns": [1, 1000]},
            {"arrival_ns": 0, "event_times_ns": [1]}]
    metrics = compute_metrics(rows, slo={"tpot_s": 1e-7, "itl_max_s": 1e-7})
    assert metrics["slo_met_count"] == 1


def test_gpu_replay_and_autoregressive_decode():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from runtime_work.bench.refresh_replay import run as replay
    from runtime_work.bench.tiny_decode import run as decode
    assert replay(2207, "cuda")["cuda_K_map"] == "exact"
    events, outputs = decode("cuda")
    assert [e[2] for e in events if e[1] == "refresh"] == [544, 672]
    assert [len(ids) for ids in outputs.values()] == [515, 515]


def test_gpu_event_and_page_bounds():
    import torch
    from runtime_work.kvguard.kernels.paged import masked_page_gather_index
    from runtime_work.kvguard.trace import GpuEventBatch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    ids = torch.tensor([256, -1], device="cuda")
    assert masked_page_gather_index(ids, 128, capacity_pages=1024).tolist() == [32768, 0]
    with pytest.raises(ValueError):
        masked_page_gather_index(ids, 1024, capacity_pages=256)
    end.record()
    end.synchronize()
    batch = GpuEventBatch()
    batch.add({}, start, end)
    assert batch.flush()[0]["gpu_ms"] > 0
