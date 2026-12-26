"""Single-stream Tiny packed backend. Byte estimates exclude weights and CUDA context."""
from .admission import MemoryAdmission, PoolBudget, RequestDemand


def estimate(pool, req, *, strict=False, chunk=4):
    pages = (req.P + req.max_new - 1 - 32)//128
    nh = pool.n * pool.h
    stage = nh * req.boundary * 128 * 2
    # Sink + tail K/V, ranges and Q, KB/KO, page table, visible, pointers.
    fixed = nh*(160*128*4 + 2*128*4 + 2*512*4) + pool.capacity*4 + 4 + pool.n*8
    # BF16 prompt, FP32 casts for last-query attention and projection scratch.
    prefill = req.P * (8 + pool.h*128*(3*2+3*4+4))
    partial = pool.h*(max(1,pages)*(4//chunk)+5)*129*4
    # Strict gathers one layer and all K words. Bound V layout expansion too.
    gather = pages*(pool.kc.size(1)*4 + pool.h*(1280*4+2048*4+512*32)) if strict else 0
    # Allow for allocator rounding, pack temporaries and per-row batching copies.
    scratch = max(prefill, partial+gather+fixed, nh*512*32) + (1<<20)
    return RequestDemand({"kv": pages*(pool.bytes()//pool.capacity), "stage": stage},
                         workspace_bytes=fixed+scratch)


def budgets(model, available):
    # Pool has already been allocated. Partition the remaining allowance.
    pool = model.pool
    stage = available//3
    admission = MemoryAdmission({"kv": PoolBudget("kv", pool.bytes()),
                                 "stage": PoolBudget("stage", stage)},
                                workspace_total=available-stage, max_wait_rounds=10000)
    return admission, lambda req: estimate(pool, req, strict=model.strict, chunk=model.chunk)


class CostTable:
    """EWMA wall ns per dispatch. Buckets distinguish phase, pages and batch."""
    def __init__(self):
        self.ns = {}

    @staticmethod
    def key(kind, req, batch):
        length = req.P if kind == "PREFILL" else req.L
        return (kind, req.phase if kind == "DECODE" else "", (length-32)//128, batch)

    def record(self, key, elapsed):
        self.ns[key] = (3*self.ns.get(key, elapsed)+elapsed)//4

    def predict(self, kind, req, fallback, batch=1):
        key = self.key(kind, req, batch)
        if key in self.ns:
            return self.ns[key]
        candidates = [k for k in self.ns if k[:2] == key[:2]]
        if not candidates:
            return fallback
        nearest = min(candidates,key=lambda k: (abs(k[2]-key[2]),abs(k[3]-batch)))
        return self.ns[nearest]
