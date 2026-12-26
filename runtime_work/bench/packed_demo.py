"""Local CUDA demo. Not a pretrained model or a throughput benchmark."""
import json
import torch
from runtime_work.kvguard.tiny_packed import PackedModel, PackedExecutor
from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.scheduler import AwarePlanner


def run(prompts=(159, 287), graphs=True, prefill_chunk=128, steps=410):
    model = PackedModel(pages=24, strict=False, graphs=graphs, prefill_chunk=prefill_chunk)
    model.engine = Engine(PackedExecutor(model), scheduler=AwarePlanner())
    for i, prompt in enumerate(prompts):
        model.engine.add(str(i), prompt_fixture="cyclic", prompt_len=prompt,
                         max_new=steps+i, arrival_ns=0)
    model.engine.drain()
    torch.cuda.synchronize()
    model.pool.reap()
    for req in model.engine.requests.values():
        if req.final_reason != "max_new":
            raise RuntimeError(req.final_reason)
    assert not model.partial and not model.caches and len(model.pool.free)==model.pool.capacity
    return dict(outputs=[r.outputs for r in model.engine.requests.values()],
                levels=[r.levels for r in model.engine.requests.values()],
                prefill_chunks=model.chunks, peak_batch=max(map(len,model.batches)),
                graph_hits=model.graphs.hits if graphs else 0,
                pool_bytes=model.pool.bytes(), mask_bytes=model.pool.mask.nbytes,
                free_pages=len(model.pool.free))


if __name__ == "__main__":
    result = run()
    result["outputs"] = list(map(len, result["outputs"]))
    result["levels"] = [list(x.shape) for x in result["levels"]]
    print(json.dumps(result, indent=2))
