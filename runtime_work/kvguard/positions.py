"""T01 pure length/position functions matching the frozen 2.48-bit refresh semantics."""
from __future__ import annotations

from dataclasses import dataclass

SINK = 32
PAGE_SIZE = 128
T_CAL = 512
MIN_PROMPT = SINK
MIN_MAX_NEW = 1


def _require_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Layout:
    full: int
    tail: int


@dataclass(frozen=True)
class WriteStep:
    write_position: int
    tail_slot: int
    visible: int
    read_packed_pages: int
    end: int
    seals_page: bool
    sealed_page: int | None


def validate_prompt_length(prompt_len: int) -> int:
    prompt_len = _require_int("prompt_len", prompt_len)
    if prompt_len < MIN_PROMPT:
        raise ValueError(f"prompt_len must be >= {MIN_PROMPT}, got {prompt_len}")
    return prompt_len


def validate_max_new(max_new: int) -> int:
    max_new = _require_int("max_new", max_new)
    if max_new < MIN_MAX_NEW:
        raise ValueError(f"max_new must be >= {MIN_MAX_NEW}, got {max_new}")
    return max_new


def layout(L: int) -> Layout:
    """Return complete 128-token pages and remaining tail for committed length L."""
    L = _require_int("L", L)
    if L < SINK:
        raise ValueError(f"L must be >= {SINK}, got {L}")
    full, tail = divmod(L - SINK, PAGE_SIZE)
    return Layout(full=full, tail=tail)


def is_seal(end: int) -> bool:
    """True when committing end (L after increment) completes a page (page >= 0)."""
    end = _require_int("end", end)
    return end >= SINK + PAGE_SIZE and (end - SINK) % PAGE_SIZE == 0


def boundary(prompt_len: int) -> int:
    """Total length L where the K map is committed (page-aligned, P+385..P+512)."""
    P = validate_prompt_length(prompt_len)
    pages = (P - SINK + T_CAL) // PAGE_SIZE
    return SINK + PAGE_SIZE * pages


def next_write(L: int) -> WriteStep:
    """Describe one decode append at committed length L before committing it."""
    L = _require_int("L", L)
    lay = layout(L)
    tail_slot = SINK + lay.tail
    visible = L + 1
    read_packed_pages = (visible - (SINK + 1)) // PAGE_SIZE
    end = L + 1
    seals = is_seal(end)
    sealed_page = (end - SINK) // PAGE_SIZE - 1 if seals else None
    return WriteStep(
        write_position=L,
        tail_slot=tail_slot,
        visible=visible,
        read_packed_pages=read_packed_pages,
        end=end,
        seals_page=seals,
        sealed_page=sealed_page,
    )


def output_tokens(decode_appends: int) -> int:
    """D decode appends produce D+1 outputs (prompt emits the first)."""
    decode_appends = _require_int("decode_appends", decode_appends)
    if decode_appends < 0:
        raise ValueError("decode_appends must be >= 0")
    return decode_appends + 1
