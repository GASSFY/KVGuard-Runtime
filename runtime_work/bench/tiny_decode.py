"""Teaching example: single-layer causal attention, random weights and dense fake quantization.

No pretrained model, tokenizer, packed storage or serving benchmark. Each DECODE
consumes the last predicted ID and attends to the actual per-request KV history.
"""
import argparse
import json

import torch
from torch.nn.functional import scaled_dot_product_attention

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.executor import GPUExecutor
from runtime_work.kvguard.policy import policy_from_tensor
from runtime_work.kvguard.replay_cache import ReplayCache
from runtime_work.kvguard.scheduler import AwarePlanner


class TinyAttention:
    def __init__(self, device):
        rng = torch.Generator().manual_seed(42)

        def weight(*shape):
            return (torch.randn(*shape, generator=rng) / shape[0] ** 0.5).to(device)

        self.embedding = weight(64, 256)
        self.projection = weight(256, 3 * 256)
        self.wo = weight(256, 256)
        self.output = weight(256, 64)
        self.norms = self.wo.norm(dim=1).view(1, 2, 128)
        self.prior = torch.tensor([[0.8, 1.2]])
        self.policy = policy_from_tensor(self.prior)
        self.device = device
        self.caches = {}
        self.events = []

    def project(self, ids, start):
        positions = torch.arange(start, start + ids.numel(), device=self.device)
        x = self.embedding[ids] + 0.1 * self.embedding[positions % 64]
        qkv = (x @ self.projection).reshape(-1, 3, 2, 128)
        return [t.transpose(0, 1).unsqueeze(0) for t in qkv.unbind(1)]

    def predict(self, q, k, v):
        # Only the last prompt position is needed for a single attention layer.
        hidden = scaled_dot_product_attention(q[:, :, -1:], k, v)
        logits = hidden.reshape(1, 256) @ self.wo @ self.output
        return int(logits.argmax().item())

    def step(self, action):
        rid = action.request_id
        req = self.engine.requests[rid]
        if action.kind == "PREFILL":
            ids = torch.arange(req.P, device=self.device) % 64
            q, k, v = self.project(ids, 0)
            token = self.predict(q, k, v)
            shape = (1, 2, req.P + req.max_new - 1, 128)
            keys, values = k.new_zeros(shape), v.new_zeros(shape)
            keys[:, :, :req.P], values[:, :, :req.P] = k, v
            cache = ReplayCache(self.policy, self.prior, self.norms, q, keys, values)
            self.caches[rid] = cache
            self.events.append([rid, "prefill", req.P, req.boundary])
            return {"token": token, "q_stats": cache.prefill()}

        cache = self.caches[rid]
        if cache.length != req.L:
            raise RuntimeError("engine and KV cache lengths diverged")
        if action.kind == "DECODE":
            pos = req.L
            q, k, v = self.project(torch.tensor([req.next_token], device=self.device), pos)
            cache.keys[:, :, pos:pos+1] = k
            cache.values[:, :, pos:pos+1] = v
            token = self.predict(q, cache.keys[:, :, :pos+1], cache.values[:, :, :pos+1])
            cache.append()  # seal only after attending to the newly written KV
            if pos == req.boundary:
                self.events.append([rid, "first_decode_after_refresh", pos + 1])
            return {"token": token}
        if action.kind == "REFRESH_GROUP":
            levels = cache.refresh()
            self.events.append([rid, "refresh", req.L, req.W, float((2 << levels).mean())])
            return {"levels": levels}
        if action.kind != "RELEASE":
            raise ValueError(action.kind)
        del self.caches[rid]
        self.events.append([rid, "release", req.L])
        return {}


@torch.inference_mode()
def run(device="cpu", prompts=(159, 160)):
    model = TinyAttention(device)
    executor = GPUExecutor(model.step)
    executor.stream_label = device
    model.engine = Engine(executor, scheduler=AwarePlanner())
    for i, p in enumerate(prompts):
        if not 32 <= p <= 4096:
            raise ValueError("teaching example supports 32..4096 prompt tokens")
        model.engine.add(str(i), prompt_fixture="cyclic_ids", prompt_len=p,
                         max_new=515, arrival_ns=0)
    model.engine.drain()
    if model.caches or any(r.final_reason != "max_new" for r in model.engine.requests.values()):
        raise RuntimeError(model.engine.summary())
    return model.events, {rid: model.engine.request_outputs(rid) for rid in model.engine.requests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    events, outputs = run(args.device)
    print(json.dumps({"example": "random weights, dense fake quantization",
                      "events": events, "last_ids": {k: v[-4:] for k, v in outputs.items()}}, indent=2))
