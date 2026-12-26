"""Fixed QKV replay for checking refresh semantics. Dense fake quantization only."""
import torch

from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks, quantize_k_by_level_map
from .positions import boundary


class ReplayCache:
    """One request. Inputs use [layer, head, time, 128], Q covers prompt only."""

    def __init__(self, policy, prior, norms, q, k, v):
        n, h, length, d = k.shape
        self.P = q.shape[2]
        if (d != 128 or k.shape != v.shape or norms.shape != (n, h, d)
                or prior.shape != (n, h) or q.shape[0] != n or q.shape[-1] != d
                or q.shape[1] % h or length < self.P):
            raise ValueError("incompatible QKV history")
        self.boundary = boundary(self.P)
        self.policy, self.prior, self.norms = policy, prior, norms
        self.blocks = precompute_wo_sorted_blocks(norms)
        self.q = q
        self.keys, self.values = k.clone(), v.clone()
        self.length = 0
        self.levels = None

    def _quantize_k(self, span):
        for i, levels in enumerate(self.levels):
            page = self.keys[i:i+1, :, span]
            page.copy_(quantize_k_by_level_map(page, levels))

    def _seal(self, end):
        span = slice(end - 128, end)
        v = self.values[:, :, span]
        v.copy_(self.policy.quantize_values(v, self.norms, self.blocks))
        if self.levels is not None:
            self._quantize_k(span)

    @torch.inference_mode()
    def prefill(self):
        if self.length:
            raise RuntimeError("duplicate prefill")
        self.q_stats = torch.stack([
            self.policy.prompt_abs_q(layer[None], self.keys.size(1)) for layer in self.q
        ])
        for end in range(160, self.P + 1, 128):
            self._seal(end)
        self.length = self.P
        return self.q_stats

    @torch.inference_mode()
    def append(self):
        if not self.length or self.length >= self.keys.size(2):
            raise RuntimeError("missing prefill or exhausted trace")
        if self.length == self.boundary and self.levels is None:
            raise RuntimeError("refresh required before next decode")
        self.length += 1
        if (self.length - 32) % 128 == 0:
            self._seal(self.length)

    @torch.inference_mode()
    def refresh(self):
        if self.length != self.boundary or self.levels is not None:
            raise RuntimeError("refresh outside calibration boundary")
        self.levels = self.policy.levels_from_cache(
            self.q_stats, self.keys[:, :, :self.length], self.prior)
        for end in range(160, self.length + 1, 128):
            self._quantize_k(slice(end - 128, end))
        return self.levels
