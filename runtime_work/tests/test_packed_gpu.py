import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_refresh():
    from runtime_work.tests.reference import build_reference
    from runtime_work.kvguard.packed import PagePool, PackedRequest, attend, strict_attention
    import numpy as np

    for prompt in (101, 2207):
        ref = build_reference(prompt, device="cuda")
        pool = PagePool(ref["norms"], ref["prior"], 50)
        padded = PagePool(ref["norms"], ref["prior"], 50, compact=False)
        assert pool.bytes() < padded.bytes() and pool.mask.nbytes == 2*50*2*2
        q, k, v = [ref[f"source_{name}"].cuda() for name in ("queries","keys","values")]
        r = PackedRequest(pool, prompt)
        r.prefill(q, k[:, :, :prompt], v[:, :, :prompt])
        b = r.boundary
        for pos in range(prompt, b + 130):
            if pos == b:
                np.testing.assert_array_equal(r.refresh(), ref["levels"])
            r.write(k[:, :, pos:pos+1], v[:, :, pos:pos+1])
            if pos in (prompt, b-1, b, b+127, b+128):
                for layer in range(2):
                    query = torch.randn(1,8,1,128, device="cuda", dtype=torch.bfloat16)
                    key = k if pos < b else ref["final_keys"].cuda()
                    sealed = 32 + 128*len(r.ids)
                    value = torch.cat([ref["final_values"].cuda()[:,:,:sealed], v[:,:,sealed:pos+1]],2)
                    keys = torch.cat([key[:,:,:sealed], k[:,:,sealed:pos+1]],2)
                    expected = torch.nn.functional.scaled_dot_product_attention(
                        query, keys[layer:layer+1], value[layer:layer+1], enable_gqa=True)
                    for chunk in (1,2,4):
                        actual = attend([r],layer,query,chunk)
                        exact = strict_attention(r,layer,query,max(1,len(r.ids)),chunk)
                        torch.testing.assert_close(actual,exact,atol=0,rtol=0)
                        torch.testing.assert_close(actual,expected,atol=.005,rtol=.01)
            r.commit()
        r.close()
        torch.cuda.synchronize()
        pool.reap()
        assert len(pool.free)==pool.capacity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_batch_isolation():
    from runtime_work.bench.packed_demo import run
    import numpy as np
    pair = run()
    assert len(pair["prefill_chunks"]) > 2
    assert pair["peak_batch"] == 2 and pair["graph_hits"] > 0
    for idx, p in enumerate((159, 287)):
        single = run((p,), graphs=False, prefill_chunk=512, steps=410+idx)
        assert pair["outputs"][idx] == single["outputs"][0]
        np.testing.assert_array_equal(pair["levels"][idx], single["levels"][0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_http():
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from runtime_work.kvguard.serve.bridge import WorkerBridge
    from runtime_work.kvguard.serve.server import create_app

    async def scenario():
        bridge = WorkerBridge(model_name="tiny-packed", backend="tiny-packed",
                              max_context=1024, queue_limit=2, output_queue_size=512)
        async with TestClient(TestServer(create_app(bridge))) as client:
            body = dict(model="tiny-packed", prompt="a"*159, max_tokens=390)
            resp = await client.post("/v1/completions", json=body)
            data = await resp.json()
            assert resp.status == 200 and data["usage"]["completion_tokens"] == 390, data
            assert data["choices"][0]["finish_reason"] == "length"
            body.update(stream=True, max_tokens=5)
            resp = await client.post("/v1/completions", json=body)
            assert "[DONE]" in await resp.text()
            assert bridge.packed is not None
    asyncio.run(scenario())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_shape_prior_and_budget():
    """Llama-8B KV geometry with synthetic data, no pretrained weights."""
    import numpy as np
    from bench.efficiency.policy_bridge import levels_from_cache
    from runtime_work.kvguard.packed import PagePool, PackedRequest
    torch.manual_seed(233)
    prior = torch.rand(32,8)
    pool = PagePool(torch.rand(32,8,128), prior, 4)
    r = PackedRequest(pool, 159)
    k,v = [torch.randn(32,8,544,128,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    q = torch.randn(32,32,159,128,device="cuda",dtype=torch.bfloat16)
    stats = r.prefill(q,k[:,:,:159],v[:,:,:159])
    for pos in range(159,544):
        r.write(k[:,:,pos:pos+1], v[:,:,pos:pos+1])
        r.commit()
    expected = levels_from_cache(stats,k,prior)
    np.testing.assert_array_equal(r.refresh(),expected)
    assert (2 << r.levels).mean() == 2.453125
    assert pool.payload_words == 321536
    assert not r.staging
    r.close()
    torch.cuda.synchronize()
    pool.reap()
    assert len(pool.free)==4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cancel_refresh_and_reuse():
    from runtime_work.kvguard.tiny_packed import PackedModel, PackedExecutor
    from runtime_work.kvguard.engine import Engine
    from runtime_work.kvguard.scheduler import AwarePlanner
    model = PackedModel(pages=4)
    engine = Engine(PackedExecutor(model), scheduler=AwarePlanner())
    model.engine = engine
    engine.add("D", prompt_fixture="cyclic", prompt_len=159, max_new=400, arrival_ns=0)
    for tick in range(400):
        engine.tick(now_ns=tick)
        if engine.requests["D"].phase == "REFRESHING":
            break
    assert not model.pool.free
    engine.abort("D")
    engine.drain()
    torch.cuda.synchronize()
    model.pool.reap()
    assert len(model.pool.free) == 4 and engine.requests["D"].cancelled
    engine.add("E", prompt_fixture="cyclic", prompt_len=544, max_new=2, arrival_ns=tick+1)
    engine.drain()
    assert engine.requests["E"].final_reason == "max_new"
    assert not model.caches
    torch.cuda.synchronize()
    model.pool.reap()
    assert sorted(model.pool.free) == list(range(4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_collision():
    from runtime_work.bench.packed_collision import run
    assert run()["peak_batch"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fused", [True, False])
def test_random_llama_strict_logits(fused):
    from runtime_work.bench.llama_parity import run
    assert run(fused=fused, prefill_chunk=128 if fused else None)["max_logit_error"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mixed_rows_preserve_attention_and_staging():
    from runtime_work.kvguard.packed import PagePool, PackedRequest, attend, strict_attention
    from runtime_work.kvguard.packed_budget import estimate
    from types import SimpleNamespace
    torch.manual_seed(78)
    pool = PagePool(torch.rand(2,2,128),torch.rand(2,2),18)
    requests = [PackedRequest(pool,p) for p in (159,287,416)]
    for i,r in enumerate(requests):
        def data(h,n):
            return torch.randn(2,h,n,128,device="cuda",dtype=torch.bfloat16)
        r.prefill(data(4,r.P),data(2,r.P),data(2,r.P))
        demand = estimate(pool,SimpleNamespace(P=r.P,max_new=400,boundary=r.boundary))
        assert demand.pools["stage"] == sum(x.nbytes for x in r.staging)
        if i==1:
            while r.length < r.boundary:
                r.write(data(2,1),data(2,1))
                r.commit()
            r.refresh()
        r.write(data(2,1),data(2,1))
    for rows in (requests,requests[::-1]):
        for layer in range(2):
            q = torch.randn(3,4,1,128,device="cuda",dtype=torch.bfloat16)
            for chunk in (1,2,4):
                out = attend(rows,layer,q,chunk,reduction_pages=6)
                for j,r in enumerate(rows):
                    ref = strict_attention(r,layer,q[j:j+1],6,chunk)
                    torch.testing.assert_close(out[j:j+1],ref,atol=0,rtol=0)
    for r in requests:
        r.commit()
        r.close()
    torch.cuda.synchronize()
    pool.reap()
    assert sorted(pool.free)==list(range(pool.capacity))
