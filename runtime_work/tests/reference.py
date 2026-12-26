"""T01 independent reference built from original make_online_policy_fns call order."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import torch

from bench.efficiency.policy_bridge import prompt_abs_q
from cot_kvguard.cot_kvguard import make_online_policy_fns
from cot_kvguard.presets import sealed_248
from runtime_work.kvguard.positions import SINK, boundary

PAGE_END_START = SINK + 128


def _digest_array(array) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


@torch.inference_mode()
def build_reference(
    prompt_len: int,
    *,
    n: int = 2,
    h: int = 2,
    g: int = 4,
    alpha: float = 1.0,
    seed: int = 342,
    extra_tail: int = 257,
    device: str = 'cpu',
) -> dict:
    """Run original quant->post callbacks on fixed random Q/K/V for one prompt length.

    Pages follow tests/test_refresh_attention.py: page index p covers token slice
    [32+128p, 32+128(p+1)) and ends at 160+128p. Cache is long enough to cover the
    page at/after the refresh boundary.
    """
    torch.manual_seed(seed)
    cfg = replace(sealed_248(), normalize_channels=alpha)
    prior = torch.rand(n, h)
    norms = torch.rand(n, h, 128)
    b = boundary(prompt_len)
    total_len = b + extra_tail
    rand = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16).to(device)
    q = rand(n, h * g, prompt_len, 128)
    k = rand(n, h, total_len, 128)
    v = rand(n, h, total_len, 128)

    quant, post, _ = make_online_policy_fns(cfg, norms, prior, use_decode_q=False)
    state = SimpleNamespace(
        extra={},
        prompt_len=prompt_len,
        left_pad=0,
        prompt_abs_q=torch.stack([prompt_abs_q(x[None], h) for x in q]),
    )
    layers = [
        SimpleNamespace(keys=k[i : i + 1].clone(), values=v[i : i + 1].clone())
        for i in range(n)
    ]
    cache = SimpleNamespace(layers=layers)
    p_cal = max(0, (max(0, prompt_len - SINK) + 512) // 128 - 1)

    pages = []
    for page, end in enumerate(range(PAGE_END_START, total_len + 1, 128)):
        span = slice(end - 128, end)
        for i in range(n):
            kh, vh = quant(i, page, k[i : i + 1, :, span], v[i : i + 1, :, span], state)
            layers[i].keys[:, :, span].copy_(kh)
            layers[i].values[:, :, span].copy_(vh)
        post(cache, 0, page, SINK, 128, state)
        present = "cal_k_map" in state.extra
        k_slices = [layer.keys[:, :, span].clone() for layer in layers]
        v_slices = [layer.values[:, :, span].clone() for layer in layers]
        pages.append(
            {
                "page": page,
                "end": end,
                "map_present": present,
                "map_sha256": _digest_array(state.extra["cal_k_map"]) if present else None,
                "k_slices": k_slices,
                "v_slices": v_slices,
                "k_mean_abs": float(torch.stack(k_slices).abs().float().mean()),
                "v_mean_abs": float(torch.stack(v_slices).abs().float().mean()),
            }
        )
    return {
        "prompt_len": prompt_len,
        "boundary": b,
        "p_cal": p_cal,
        "calibration_page": b,
        "q_abs": state.prompt_abs_q,
        "levels": state.extra.get("cal_k_map"),
        "prior": prior,
        "norms": norms,
        "alpha": alpha,
        "pages": pages,
        "final_keys": torch.stack([layer.keys[0] for layer in layers]),
        "final_values": torch.stack([layer.values[0] for layer in layers]),
        "source_queries": q,
        "source_keys": k,
        "source_values": v,
    }
