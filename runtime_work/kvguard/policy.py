"""T01 policy adapter: forward original policy functions and record provenance."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from bench.efficiency.policy_bridge import (
    calibration_pages as _calibration_pages,
    levels_from_cache as _levels_from_cache,
    prompt_abs_q as _prompt_abs_q,
    quantize_values as _quantize_values,
)
from cot_kvguard.offline_prior import load_prior_artifact
from cot_kvguard.presets import SEALED_PRIOR, sealed_248

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
DEFAULT_POLICY_NAME = "CoT-KVGuard-all-sealed-2.48"


def tensor_digest(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(contiguous.shape)).encode("utf-8"))
    digest.update(str(contiguous.dtype).encode("utf-8"))
    digest.update(contiguous.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ServingPolicy:
    """Immutable record of the serving policy plus direct function forwarding."""

    name: str
    alpha: float
    prior_kind: str | None
    prior_shape: tuple[int, ...]
    prior_sha256: str
    prior_path: str | None
    k_target_bits: float
    v_target_bits: float
    model: str = MODEL_NAME
    prior_tensor_digest: str | None = None

    def calibration_pages(self, prompt_len: int) -> int:
        return _calibration_pages(prompt_len)

    def prompt_abs_q(self, query: torch.Tensor, h: int) -> torch.Tensor:
        return _prompt_abs_q(query, h)

    def levels_from_cache(
        self,
        q_abs: torch.Tensor,
        keys: torch.Tensor,
        prior: torch.Tensor,
    ) -> "object":
        if self.prior_tensor_digest and tensor_digest(prior) != self.prior_tensor_digest:
            raise ValueError("prior tensor differs from the recorded policy")
        return _levels_from_cache(q_abs, keys, prior, alpha=self.alpha)

    def quantize_values(self, v: torch.Tensor, norms: torch.Tensor, blocks) -> torch.Tensor:
        return _quantize_values(v, norms, blocks)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "alpha": self.alpha,
            "prior_kind": self.prior_kind,
            "prior_shape": list(self.prior_shape),
            "prior_sha256": self.prior_sha256,
            "prior_path": self.prior_path,
            "k_target_bits": self.k_target_bits,
            "v_target_bits": self.v_target_bits,
        }


def _targets() -> tuple[float, float]:
    cfg = sealed_248()
    return float(cfg.k_target_bits), float(2.0 + 0.125 * cfg.v_int4_tiles)


def policy_from_tensor(
    prior: torch.Tensor,
    *,
    alpha: float = 1.0,
    name: str = DEFAULT_POLICY_NAME,
    prior_kind: str = "synthetic",
    prior_sha256: str | None = None,
) -> ServingPolicy:
    if not isinstance(prior, torch.Tensor) or prior.ndim != 2:
        raise ValueError("prior must be a 2-D tensor")
    k_bits, v_bits = _targets()
    return ServingPolicy(
        name=name,
        alpha=float(alpha),
        prior_kind=prior_kind,
        prior_shape=tuple(int(x) for x in prior.shape),
        prior_sha256=prior_sha256 or tensor_digest(prior),
        prior_path=None,
        prior_tensor_digest=tensor_digest(prior),
        k_target_bits=k_bits,
        v_target_bits=v_bits,
    )


def policy_from_file(
    prior_path: str | Path = SEALED_PRIOR,
    *,
    alpha: float = 1.0,
    name: str = DEFAULT_POLICY_NAME,
) -> ServingPolicy:
    """Load a prior file, validate its all-sealed provenance and record its digest."""
    path = Path(prior_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prior file missing: {path}")
    prior, meta = load_prior_artifact(path)
    if not prior.isfinite().all() or prior.min() < 0 or prior.max() <= 0:
        raise ValueError("invalid head weights")
    if meta.get("kind") != "all_sealed":
        raise ValueError(f"Expected all_sealed prior at {path}, got kind={meta.get('kind')!r}")
    if meta.get("model") != MODEL_NAME or tuple(prior.shape) != (32, 8):
        raise ValueError(f"Unexpected prior model/shape: {meta.get('model')!r} {tuple(prior.shape)}")
    k_bits, v_bits = _targets()
    return ServingPolicy(
        name=name,
        alpha=float(alpha),
        prior_kind=meta.get("kind"),
        prior_shape=tuple(int(x) for x in prior.shape),
        prior_sha256=file_digest(path),
        prior_path=str(path),
        prior_tensor_digest=tensor_digest(prior),
        k_target_bits=k_bits,
        v_target_bits=v_bits,
    )
