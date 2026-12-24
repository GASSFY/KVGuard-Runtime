"""T05 V mask16 group addressing derived from MixedStream._seal_batch flatten order."""
from __future__ import annotations

from dataclasses import dataclass

SINK = 32
PAGE_SIZE = 128
HEAD_DIM = 128
GROUPS_PER_ROW = 4
TILES = 16
INT4_TILES = 4
WORDS_PER_HEAD = 1280
BASE_BITS = 2
INT4_BITS = 4
MASK_LIMIT = 1 << TILES
GROUP_COUNT_PER_HEAD = PAGE_SIZE * GROUPS_PER_ROW


def validate_mask(mask: int) -> int:
    if isinstance(mask, bool) or not isinstance(mask, int):
        raise TypeError(f"mask must be int, got {type(mask).__name__}")
    if not 0 <= mask < MASK_LIMIT:
        raise ValueError(f"mask out of 16-bit range: {mask}")
    count = mask.bit_count()
    if count != INT4_TILES:
        raise ValueError(f"mask must have exactly {INT4_TILES} INT4 tiles, got {count}")
    return mask


def _require_index(name: str, value: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if not 0 <= value < upper:
        raise ValueError(f"{name} out of range [0,{upper}): {value}")
    return value


def validate_head(h: int) -> int:
    if isinstance(h, bool) or not isinstance(h, int):
        raise TypeError("h must be int")
    if h < 0:
        raise ValueError(f"head index must be >= 0, got {h}")
    return h


def tile_bits(mask: int) -> tuple[int, ...]:
    """Per-tile width in bits, index t = 4*a + c (same as mask bit position)."""
    validate_mask(mask)
    return tuple(INT4_BITS if (mask >> t) & 1 else BASE_BITS for t in range(TILES))


@dataclass(frozen=True)
class GroupAddress:
    head: int
    row: int
    channel_block: int
    tile: int
    group: int
    bits: int
    start: int
    word: int
    shift: int
    code_mask: int


@dataclass(frozen=True)
class ChannelLocation:
    row: int
    channel: int
    group: int
    bits: int
    start: int
    word: int
    shift: int


def group_location(mask: int, h: int, r: int, c: int) -> tuple[int, int, int, int]:
    """Return (bits, start, group, tile) for one (row r, 32-channel block c) group."""
    validate_mask(mask)
    validate_head(h)
    _require_index("r", r, PAGE_SIZE)
    _require_index("c", c, GROUPS_PER_ROW)
    a, u = divmod(r, 32)
    t = 4 * a + c
    g = GROUPS_PER_ROW * r + c  # within-head group index; absolute has +512*h
    b = BASE_BITS + 2 * ((mask >> t) & 1)
    before = (mask & ((1 << (4 * a)) - 1)).bit_count()
    rowmask = (mask >> (4 * a)) & 15
    extra = 32 * before + u * rowmask.bit_count() + (rowmask & ((1 << c) - 1)).bit_count()
    start = WORDS_PER_HEAD * h + 2 * (4 * r + c) + 2 * extra
    return b, start, GROUPS_PER_ROW * PAGE_SIZE * h + g, t


def channel_location(mask: int, h: int, r: int, d: int) -> ChannelLocation:
    """Map one ordered channel d of row r to its 32-bit word and shift."""
    validate_mask(mask)
    _require_index("d", d, HEAD_DIM)
    c, i = divmod(d, 32)
    b, start, g, _ = group_location(mask, h, r, c)
    word = start + (i & (b - 1))
    shift = (i // b) * b
    if not WORDS_PER_HEAD * h <= word < WORDS_PER_HEAD * (h + 1):
        raise IndexError(f"word {word} outside head {h} range")
    return ChannelLocation(row=r, channel=d, group=g, bits=b, start=start, word=word, shift=shift)


def group_address(mask: int, h: int, r: int, d: int) -> GroupAddress:
    """Return full scalar addressing record for input row r and channel d."""
    loc = channel_location(mask, h, r, d)
    b, start, g, t = group_location(mask, h, r, d // 32)
    return GroupAddress(
        head=h,
        row=r,
        channel_block=d // 32,
        tile=t,
        group=g,
        bits=b,
        start=start,
        word=loc.word,
        shift=loc.shift,
        code_mask=(1 << b) - 1,
    )


def extract_code(unsigned_word: int, shift: int, bits: int) -> int:
    if unsigned_word < 0:
        raise ValueError("unsigned_word must be >= 0")
    if bits not in (BASE_BITS, INT4_BITS):
        raise ValueError(f"unsupported bits: {bits}")
    if shift < 0 or shift + bits > 32:
        raise ValueError(f"shift {shift} with bits {bits} exceeds 32-bit word")
    return (unsigned_word >> shift) & ((1 << bits) - 1)


def read_signed_int16_as_16bit(value: int) -> int:
    """Cover the highest bit before masking: sign-extended int16 -> int32 -> & 0xffff."""
    if not -(1 << 15) <= value < (1 << 15):
        raise ValueError(f"not an int16 value: {value}")
    widened = int(value) & 0xFFFF
    return widened if widened < (1 << 15) else widened - (1 << 16)


def unsigned_from_int16(value: int) -> int:
    """Simulate int16 load -> int32 sign extension -> & 0xffff."""
    if not -(1 << 15) <= value < (1 << 15):
        raise ValueError(f"not an int16 value: {value}")
    # Python int has arbitrary width; sign extension then mask yields the same 16-bit pattern.
    return (int(value) | (~0xFFFF if value < 0 else 0)) & 0xFFFF


def head_span_bytes(mask: int) -> int:
    """Total bytes one head's compressed vb/vo tables occupy (16-bit mask only)."""
    validate_mask(mask)
    return WORDS_PER_HEAD * 4
