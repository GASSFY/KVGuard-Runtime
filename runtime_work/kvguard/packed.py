"""CUDA single-stream paged cache. Shared pool, private request histories."""
from collections import deque

import torch
import triton
from cot_kvguard.cot_kvguard import build_k_level_map, precompute_wo_sorted_blocks
from cot_kvguard.kernels.mixed_stream import MixedStream, _restore
from cot_kvguard.presets import sealed_248
from .kernels.mask_attention import _partial
from .positions import boundary


class PagePool:
    def __init__(self, norms, prior, capacity, compact=True):
        self.n, self.h, d = norms.shape
        if d != 128 or capacity < 1 or prior.shape != (self.n, self.h):
            raise ValueError("invalid page pool")
        if not prior.isfinite().all() or prior.min() < 0 or prior.max() <= 0:
            raise ValueError("invalid prior")
        self.prior = prior.detach().cpu().clone()
        self.norms = norms.cuda().float()
        self.order, _, self.weights = precompute_wo_sorted_blocks(self.norms)
        self.capacity = capacity
        self.free = deque(reversed(range(capacity)))
        self.retired = []
        self.stream = torch.cuda.current_stream()
        def buf(width, dtype=torch.int32):
            return torch.empty(self.n, capacity, self.h * width, device="cuda", dtype=dtype)
        self.vc = buf(1280)
        self.mask = buf(1, torch.int16)
        self.vm = buf(1024, torch.float32)
        self.km = buf(1024, torch.float32)
        # A physical page holds ALL layers. Global ranking fixes total words
        # regardless of which layer won the high-precision channels.
        self.compact = compact
        cfg = sealed_248()
        count = self.n * self.h * 128
        n8 = round(count * cfg.k_int8_frac)
        n4 = max(0, min(count-n8, round(((cfg.k_target_bits-2)*count-6*n8)/2)))
        self.payload_words = 4*(2*count+6*n8+2*n4)
        width = self.payload_words if compact else self.n*self.h*512*8
        self.kc = torch.empty(capacity, width, dtype=torch.int32, device="cuda")

    def reap(self):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("pool belongs to another stream")
        pending = []
        for event, ids in self.retired:
            if event.query():
                self.free.extend(ids)
            else:
                pending.append((event, ids))
        self.retired = pending

    def allocate(self):
        self.reap()
        if not self.free:
            raise MemoryError("physical page pool exhausted")
        return self.free.popleft()

    def bytes(self):
        return sum(x.nbytes for x in (self.kc, self.vc, self.km, self.vm, self.mask))


class PackedRequest:
    def __init__(self, pool, prompt):
        self.pool = pool
        self.P = prompt
        self.boundary = boundary(prompt)
        self.length = 0
        self.visible = torch.empty(1, device='cuda', dtype=torch.int32)
        self.ids = []
        self.closed = False
        self.layers_written = 0
        self.written = False
        self.levels = None
        n, h = pool.n, pool.h
        self.k = torch.zeros(n, h, 160, 128, device="cuda", dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        self.table = torch.full((pool.capacity,), -1, dtype=torch.int32, device="cuda")
        self.staging = [self.k.new_empty(h, self.boundary, 128) for _ in range(n)]
        self.stage_ptrs = torch.tensor([x.data_ptr() for x in self.staging], device="cuda")
        self.ranges = torch.zeros(n, h, 128, device="cuda")
        self.kb = torch.zeros(n, h*512, device="cuda", dtype=torch.int32)
        self.ko = torch.zeros_like(self.kb)

    def close(self):
        if not self.closed:
            self.pool.reap()
            self.pool.retired.append((self.pool.stream.record_event(), tuple(self.ids)))
            self.ids.clear()
            self.staging.clear()
            self.closed = True

    def _pack(self, layer, pid, k=None, v=None):
        pool = self.pool
        row = slice(layer, layer+1)
        physical = slice(pid, pid+1)
        vb = torch.empty(1, pool.h*512, device="cuda", dtype=torch.int32)
        vo = torch.empty_like(vb)
        MixedStream._seal_batch(
            k, v, pool.order[row], pool.norms[row], pool.weights[row],
            self.kb[row], self.ko[row], pool.kc[physical], pool.vc[layer, physical],
            pool.km[layer, physical], pool.vm[layer, physical], vb, vo)
        if v is not None:
            tiles = vb.view(pool.h, 4, 32, 4)[:, :, 0].reshape(pool.h, 16)
            mask = ((tiles == 4).int() << torch.arange(16, device="cuda")).sum(-1)
            pool.mask[layer, pid].copy_(mask)

    def _seal(self, k, v):
        page = len(self.ids)
        pid = self.pool.allocate()
        self.ids.append(pid)
        if self.levels is None:
            self.ranges.add_(k.amax(2).float() - k.amin(2).float())
        for layer in range(self.pool.n):
            self._pack(layer, pid, None if self.levels is None else k[layer:layer+1],
                       v[layer:layer+1])
        self.table[page] = pid

    def prefill(self, q, k, v):
        from bench.efficiency.policy_bridge import prompt_abs_q
        self.pool.reap()
        if (self.closed or self.length or k.shape != (self.pool.n, self.pool.h, self.P, 128)
                or v.shape != k.shape or q.shape[2] != self.P or q.shape[0] != self.pool.n
                or any(x.dtype != torch.bfloat16 or not x.is_cuda for x in (q,k,v))):
            raise ValueError("invalid BF16 prompt")
        self.q_stats = torch.stack([prompt_abs_q(t[None], self.pool.h) for t in q])
        full, tail = divmod(self.P - 32, 128)
        for i, stage in enumerate(self.staging):
            stage[:, :self.P].copy_(k[i])
        for src, dst in ((k, self.k), (v, self.v)):
            dst[:, :, :32].copy_(src[:, :, :32])
            if tail:
                dst[:, :, 32:32+tail].copy_(src[:, :, -tail:])
        for j in range(full):
            s = slice(32+j*128, 160+j*128)
            self._seal(k[:, :, s], v[:, :, s])
        self.length = self.P
        self.visible.fill_(self.P + 1)
        return self.q_stats

    def write(self, k, v):
        self.pool.reap()
        if self.closed or self.written or not self.length or (self.length >= self.boundary and self.levels is None):
            raise RuntimeError("request not ready for decode")
        for i in range(self.pool.n):
            self.write_layer(i, k[i], v[i])

    def write_layer(self, layer, k, v):
        if (layer != self.layers_written or layer >= self.pool.n or self.closed
                or not self.length or (self.length >= self.boundary and self.levels is None)):
            raise RuntimeError("out-of-order layer write")
        pos = 32 + (self.length - 32) % 128
        self.k[layer, :, pos:pos+1].copy_(k)
        self.v[layer, :, pos:pos+1].copy_(v)
        self.written = True
        self.layers_written += 1

    def commit(self):
        if self.layers_written != self.pool.n or self.closed:
            raise RuntimeError('commit requires one write')
        self.written = False
        self.layers_written = 0
        self.length += 1
        self.visible.add_(1)
        if (self.length - 32) % 128 == 0:
            if self.levels is None:
                # The attention kernel reads unfinished K from the tail, so only
                # copy into per-layer staging once a page is complete.
                for i, stage in enumerate(self.staging):
                    stage[:, self.length-128:self.length].copy_(self.k[i, :, 32:])
            self._seal(self.k[:, :, 32:], self.v[:, :, 32:])

    def refresh(self):
        self.pool.reap()
        if self.closed or self.written or self.length != self.boundary or self.levels is not None:
            raise RuntimeError("invalid refresh")
        cfg = sealed_248()
        levels = build_k_level_map(self.q_stats, self.ranges / len(self.ids),
                                   kh_mode="offline_prior", offline_head_prior=self.pool.prior,
                                   target_k_bits=cfg.k_target_bits, k_int8_frac=cfg.k_int8_frac,
                                   normalize_channels=True)
        bits = 2 << torch.as_tensor(levels, device="cuda", dtype=torch.int32)
        self.kb.view(self.pool.n, self.pool.h, 4, 128).copy_(bits[:, :, None])
        self.ko.copy_(self.kb.cumsum(1, dtype=torch.int32) - self.kb)
        widths = self.kb.sum(1, dtype=torch.int32)
        if int(widths.sum()) != self.pool.payload_words:
            raise RuntimeError("unexpected global K budget")
        if self.pool.compact:
            offsets = widths.cumsum(0, dtype=torch.int32) - widths
        else:
            offsets = torch.arange(self.pool.n, device="cuda") * (self.pool.h*512*8)
        self.ko.add_(offsets[:, None])
        for i in range(self.pool.n):
            for j, pid in enumerate(self.ids):
                start = 32 + 128*j
                self._pack(i, pid, self.staging[i][None, :, start:start+128])
            self.staging[i] = None  # last reader on the owning stream has been submitted
        self.staging.clear()
        self.levels = levels
        return levels


def attend(requests, layer, q, chunk=4, graphs=None, reduction_pages=None):
    """Call between write and commit. A zero per-row stride selects packed K."""
    pool = requests[0].pool
    pool.reap()
    batch, heads, one, dim = q.shape
    g = heads // pool.h
    if (batch != len(requests) or one != 1 or dim != 128 or heads != g*pool.h
            or not 1 <= g <= 16 or chunk not in (1, 2, 4) or q.dtype != torch.bfloat16
            or not q.is_cuda or any(r.pool is not pool or r.closed or not 0 <= layer < r.layers_written for r in requests)):
        raise ValueError("incompatible attention batch")
    stage = any(r.levels is None for r in requests)
    pages = max(1, max(len(r.ids) for r in requests))
    # Match the frozen runner's reduction tree when replaying fixed capacities.
    if reduction_pages is not None:
        if not pages <= reduction_pages <= pool.capacity:
            raise ValueError("invalid reduction width")
        pages = reduction_pages
    def rows(field):
        if batch == 1:
            return getattr(requests[0], field)[layer:layer+1]
        return torch.stack([getattr(r, field)[layer] for r in requests])
    if batch == 1:
        table = requests[0].table[None, :pages]
        lengths = requests[0].visible
    else:
        table = torch.stack([r.table[:pages] for r in requests])
        lengths = torch.cat([r.visible for r in requests])
    ptr, stride = None, 0
    if stage and batch == 1:
        ptr, stride = requests[0].stage_ptrs[layer:layer+1], requests[0].boundary
    elif stage:
        # Never expose a stale staging pointer after refresh. Graph capture
        # stays disabled until every row has switched to the shared pool.
        ptr = torch.tensor([(r.staging[layer].data_ptr(), r.boundary)
                            if r.levels is None else (0, 0) for r in requests],
                           device=q.device, dtype=torch.int64)
        stride = -1
    args = (q.contiguous(), rows("k"), rows("v"), rows("kb"), rows("ko"), table, lengths)
    if graphs is not None and not stage:
        return graphs.run(pool, layer, args, chunk)
    return launch(pool, layer, *args, chunk, ptr, stride)


def launch(pool, layer, q, k, v, kb, ko, table, lengths, chunk, ptr=None, dense_t=0):
    batch, heads = q.shape[:2]
    g = heads // pool.h
    n = table.shape[1]*(4//chunk)+5
    p = torch.empty(batch, heads, n, 128, device="cuda")
    l = torch.empty(batch, heads, n, device="cuda")
    out = torch.empty_like(q)
    _partial[(pool.h,n,batch)](q,k,v,pool.kc,pool.vc[layer],pool.km[layer],
        pool.vm[layer],kb,ko,pool.mask[layer].view(torch.uint8),table,pool.order[layer],lengths,p,l,
        pool.h,g,n,128,pool.kc.shape[-1],pool.vc.shape[-1],chunk,ptr,dense_t,0,
        num_warps=2,enable_fp_fusion=False)
    for i in range(batch):
        _restore[(heads,)](p[i],l[i],out[i],pool.order[layer],g,n,
                            triton.next_power_of_2(n),num_warps=4)
    return out


def strict_attention(req, layer, q, pages, chunk=4):
    """Parity path. Restore contiguous packed order and use the original reductions.

    Temporary gathers are intentionally separate from the fast paged benchmark.
    """
    from cot_kvguard.kernels.mixed_stream import _partial as original
    pool = req.pool
    pool.reap()
    if req.closed or layer >= req.layers_written or not len(req.ids) <= pages <= pool.capacity:
        raise ValueError("invalid parity request")
    ids = req.table[:len(req.ids)].long()
    def gather(x):
        return x.index_select(0, ids)
    mask = gather(pool.mask[layer]).int()
    tile = (mask[..., None] >> torch.arange(16,device="cuda")) & 1
    vb = (2+2*tile).view(len(req.ids),pool.h,4,1,4).expand(-1,-1,-1,32,-1)
    vb = vb.reshape(len(req.ids),pool.h*512).to(torch.uint8)
    vo = (vb.cumsum(1,dtype=torch.int32)-vb).to(torch.int16)
    stage = req.levels is None
    ptr = req.stage_ptrs[layer:layer+1] if stage else None
    n = pages*(4//chunk)+5
    g = q.size(1)//pool.h
    partial = torch.empty(q.size(1),n,128,device="cuda")
    logs = torch.empty(q.size(1),n,device="cuda")
    out = torch.empty_like(q,memory_format=torch.contiguous_format)
    original[(pool.h,n)](q,req.k[layer],req.v[layer],
        pool.kc if stage else gather(pool.kc),gather(pool.vc[layer]),
        pool.km[layer] if stage else gather(pool.km[layer]),gather(pool.vm[layer]),
        req.kb[layer],req.ko[layer],vb,vo,pool.order[layer],req.visible,partial,logs,
        pool.h,g,n,q.stride(1),pool.kc.size(-1),pool.vc.size(-1),chunk,
        ptr,req.boundary if stage else 0,0,num_warps=2,enable_fp_fusion=False)
    _restore[(q.size(1),)](partial,logs,out,pool.order[layer],g,n,
                           triton.next_power_of_2(n),num_warps=4)
    return out
