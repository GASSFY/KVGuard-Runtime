"""T05 CPU tests: V mask16 addressing, oracle enumeration and checks.json."""
from __future__ import annotations

from runtime_work.bench.check_layout import check, check_invalid_inputs, oracle_group_layout
from runtime_work.kvguard.v_layout import (
    channel_location,
    extract_code,
    group_address,
    head_span_bytes,
    read_signed_int16_as_16bit,
    tile_bits,
    unsigned_from_int16,
    validate_mask,
)


def test_cpu_hand_sample_and_single_head_bounds():
    mask = 0x1111
    assert validate_mask(mask) == mask
    assert sum(tile_bits(mask)) == 16 * 2 + 4 * 2
    widths, starts = oracle_group_layout(mask)
    assert int(widths[0].sum()) == 10
    addr = group_address(mask, 0, 1, 32)
    assert (addr.bits, addr.start) == (2, 14)
    assert (addr.word, addr.shift) == (14, 0)
    assert addr.group == 4 * 1 + 1
    assert addr.tile == 1
    assert starts[1, 0] == 10
    assert group_address(mask, 1, 0, 0).start == 1280
    last = group_address(mask, 0, 127, 127)
    assert 0 <= last.start < 1280
    assert 0 <= last.word < 1280
    assert head_span_bytes(mask) == 1280 * 4

    # Highest bit int16 handling before masking.
    assert unsigned_from_int16(-1) == 0xFFFF
    assert read_signed_int16_as_16bit(-1) == -1
    assert extract_code(0xFFFFFFFF, 0, 4) == 15
    assert extract_code(0xFFFFFFFF, 4, 4) == 15


def test_cpu_invalid_popcount_and_indices():
    res = check_invalid_inputs()
    assert res == {"mask_expected": 5, "mask_rejected": 5,
                   "index_expected": 5, "index_rejected": 5}
    for bad_mask in (0, 0xFFFF, 0x111, 1 << 16, -1):
        try:
            validate_mask(bad_mask)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"accepted invalid mask {bad_mask}")
    try:
        group_address(0x1111, -1, 0, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted negative head")
    try:
        channel_location(0x1111, 0, 0, 128)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted channel 128")


def test_cpu_exhaustive_all_1820_masks():
    result = check()
    assert result["counts"]["masks"] == 1820
    assert result["counts"]["groups"] == 1820 * 512
    assert result["counts"]["channels_vectorized"] == 1820 * 128 * 128
    assert result["counts"]["channels_scalar"] == 1820 * 9 * 32
    assert result["failures"] == {"mask": 0, "group": 0, "channel": 0}
    assert len(result["per_mask"]) == 1820
    assert all(row["fail_mask"] == row["fail_group"] == row["fail_channel"] == 0
               for row in result["per_mask"])
