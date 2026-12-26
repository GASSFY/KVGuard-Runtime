"""T10 paged address helpers: mask invalid physical ids before computing addresses."""
from __future__ import annotations

import torch


def masked_page_addresses(physical_ids: torch.Tensor, stride_words: int,
                          word_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (addresses, valid_mask) with invalid (-1) slots never used as negative indices."""
    if physical_ids.is_floating_point() or physical_ids.dtype == torch.bool:
        raise TypeError("physical_ids must be an integer tensor")
    if stride_words <= 0:
        raise ValueError("stride_words must be > 0")
    valid = physical_ids >= 0
    # Clamp invalid entries to 0 BEFORE multiplication, then rely on valid mask.
    safe_ids = physical_ids.clamp_min(0).to(torch.int64)
    addresses = safe_ids * int(stride_words) + int(word_offset)
    # Mask invalid addresses back to 0 so a caller that ignores the mask cannot wrap.
    addresses = torch.where(valid, addresses, torch.zeros_like(addresses))
    if bool((addresses[valid] < 0).any()) if bool(valid.any()) else False:
        raise ValueError("negative address for valid block")
    return addresses, valid


def masked_page_gather_index(physical_ids: torch.Tensor, stride_words: int, *, capacity_pages: int) -> torch.Tensor:
    """Integer index per entry for flattened page lookup; invalid entries map to 0 with valid mask."""
    addresses, valid = masked_page_addresses(physical_ids, stride_words, 0)
    if capacity_pages <= 0 or bool((physical_ids >= capacity_pages).any()):
        raise ValueError("physical id exceeds pool capacity")
    return torch.where(valid, addresses, torch.zeros_like(addresses))
