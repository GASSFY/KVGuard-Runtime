"""Single-layer random model. BF16 cache, real packed attention and batched decode."""
import time

import torch
from runtime_work.bench.tiny_decode import TinyAttention
from .executor import CompletionEvent, GPUExecutor
from .graphs import AttentionGraphs
from .packed import PagePool, PackedRequest, attend, strict_attention


class PackedModel(TinyAttention):
    def __init__(self, pages=64, graphs=False, chunk=4, prefill_chunk=512, strict=True):
        super().__init__("cuda")
        from .packed_budget import CostTable
        self.costs = CostTable()
        self.strict = strict
        if strict and graphs:
            raise ValueError('graph replay is experimental only')
        self.pool = PagePool(self.norms, self.prior, pages)
        self.graphs = AttentionGraphs(self.pool) if graphs else None
        self.chunk = chunk
        if prefill_chunk < 1:
            raise ValueError("chunk must be positive")
        self.prefill_chunk = prefill_chunk
        self.partial = {}
        self.chunks = []
        self.inputs = {}
        self.batches = []

    def prefill(self, rid):
        req = self.engine.requests[rid]
        if rid not in self.partial:
            seq = self.inputs.pop(rid, None)
            ids = (torch.arange(req.P, device="cuda") % 64 if seq is None
                   else torch.tensor(seq, device="cuda") % 64)
            if ids.numel() != req.P:
                raise ValueError("prompt length mismatch")
            # Keep a single BF16 prompt buffer. Projection chunks no longer
            # retain full FP32 storage or require a final concatenation.
            buf = torch.empty(3,1,self.pool.h,req.P,128,device=ids.device,dtype=torch.bfloat16)
            self.partial[rid] = (ids, buf)
        ids, blocks = self.partial[rid]
        # Yield after a projection chunk. Reduce the chunk under decode pressure.
        active = sum(r.phase in ("CALIBRATING", "PACKED") for r in self.engine.requests.values())
        start = req.prefilled
        end = min(req.P, start + max(1, self.prefill_chunk // (1+active)))
        for dst, src in zip(blocks,self.project(ids[start:end], start)):
            dst[:,:,start:end].copy_(src)
        del src
        self.chunks.append((rid, start, end))
        if end < req.P:
            return {"prefilled": end}
        del self.partial[rid]
        # Last-query-only attention is valid here because the model has one layer.
        # Preserve original prompt order for the 1024-token Q reduction.
        q,k,v = blocks.unbind(0)
        token = self.predict(q.float(), k.float(), v.float())
        cache = PackedRequest(self.pool, req.P)
        self.caches[rid] = cache
        return {"token": token, "q_stats": cache.prefill(q,k,v)}

    def decode(self, rids):
        reqs = [self.engine.requests[rid] for rid in rids]
        caches = [self.caches[rid] for rid in rids]
        ids = torch.tensor([req.next_token for req in reqs], device="cuda")
        pos = torch.tensor([req.L for req in reqs], device="cuda")
        x = self.embedding[ids] + 0.1*self.embedding[pos % 64]
        q,k,v = (x @ self.projection).reshape(len(rids),3,2,1,128).bfloat16().unbind(1)
        for i, cache in enumerate(caches):
            if cache.length != reqs[i].L:
                raise RuntimeError("cache length mismatch")
            cache.write(k[i:i+1], v[i:i+1])
        if self.strict:
            hidden = torch.cat([
                strict_attention(cache, 0, q[i:i+1], max(1,(req.P+req.max_new-1-32)//128), self.chunk)
                for i,(cache,req) in enumerate(zip(caches,reqs))
            ])
        else:
            hidden = attend(caches, 0, q, self.chunk, self.graphs)
        logits = hidden.flatten(1).float() @ self.wo @ self.output
        for cache in caches:
            cache.commit()
        self.batches.append(tuple(rids))
        return [{"token": t} for t in logits.argmax(1).tolist()]

    def step(self, action):
        rid = action.request_id
        if action.kind == "RELEASE":
            self.partial.pop(rid, None)
            self.inputs.pop(rid, None)
            self.engine.requests[rid].q_stats = None
            cache = self.caches.pop(rid, None)
            if cache is not None:
                cache.close()
            return {}
        if action.kind == "PREFILL":
            return self.prefill(rid)
        if action.kind == "REFRESH_GROUP":
            return {"levels": self.caches[rid].refresh(), "staging_released": True}
        return self.decode([rid])[0]


class PackedExecutor(GPUExecutor):
    def __init__(self, model):
        super().__init__(model.step)
        self.model = model

    @torch.inference_mode()
    def poll(self, now_ns):
        if not self._queued:
            return []
        def packed(entry):
            action = entry["action"]
            return not self.model.strict and action.kind == "DECODE"
        # Consume a scheduling round together so ready rows can join or leave.
        entries, self._queued = self._queued, []
        groups = [[e] for e in entries if not packed(e)]
        rows = [e for e in entries if packed(e)]
        if rows:
            groups.append(rows)
        events = []
        for group in groups:
            actions = [e["action"] for e in group]
            key = self.model.costs.key(actions[0].kind,
                self.model.engine.requests[actions[0].request_id],len(group))
            start = time.perf_counter_ns()
            try:
                results = (self.model.decode([a.request_id for a in actions])
                           if len(group)>1 else [self.step_fn(actions[0])])
                self.model.costs.record(key,time.perf_counter_ns()-start)
                error = None
            except Exception as exc:
                results = [None]*len(group)
                error = f"{type(exc).__name__}: {exc}"
            for entry, result in zip(group, results):
                events.append(CompletionEvent(ticket=entry["ticket"], action=entry["action"],
                    virtual_ts_ns=time.perf_counter_ns(), simulated=False,
                    ok=error is None, error=error, result=result))
        return events
