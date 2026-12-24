"""T05 exhaustive V mask16 address checker against an independent prefix-sum oracle."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from runtime_work.kvguard.v_layout import (
    GROUPS_PER_ROW,
    HEAD_DIM,
    INT4_TILES,
    PAGE_SIZE,
    TILES,
    WORDS_PER_HEAD,
    channel_location,
    group_address,
    validate_mask,
)

CHANNELS_PER_HEAD = PAGE_SIZE * HEAD_DIM


def oracle_group_layout(mask: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent oracle: expand 16 tile widths to [4,32,4], flatten, exclusive prefix sum."""
    validate_mask(mask)
    bits = [4 if (mask >> t) & 1 else 2 for t in range(TILES)]
    tile = np.asarray(bits, dtype=np.int32).reshape(4, 4)  # [a, c]
    widths = np.repeat(tile[:, None, :], 32, axis=1).reshape(PAGE_SIZE, GROUPS_PER_ROW)
    flat = widths.reshape(-1)
    starts = np.concatenate(([0], np.cumsum(flat)[:-1])).astype(np.int32)
    assert int(flat.sum()) == WORDS_PER_HEAD
    return flat.reshape(PAGE_SIZE, GROUPS_PER_ROW), starts.reshape(PAGE_SIZE, GROUPS_PER_ROW)


def _candidate_vectors(mask: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized version of the closed-form candidate formula."""
    r = np.arange(PAGE_SIZE, dtype=np.int32)[:, None]
    c = np.arange(GROUPS_PER_ROW, dtype=np.int32)[None, :]
    a = r // 32
    u = r % 32
    b = 2 + 2 * ((mask >> (4 * a + c)) & 1)
    before = np.array([(mask & ((1 << (4 * x)) - 1)).bit_count() for x in range(4)], dtype=np.int32)
    rowmask = np.array([(mask >> (4 * x)) & 15 for x in range(4)], dtype=np.int32)
    row_pop = np.array([int(x).bit_count() for x in rowmask], dtype=np.int32)
    prefix_pop = np.zeros((4, 4), dtype=np.int32)
    for aa in range(4):
        for cc in range(4):
            prefix_pop[aa, cc] = (int(rowmask[aa]) & ((1 << cc) - 1)).bit_count()
    extra = 32 * before[a] + u * row_pop[a] + prefix_pop[a, c]
    start = 2 * (4 * r + c) + 2 * extra
    return b, start


def check(limit_masks: int | None = None) -> dict:
    masks = [
        sum(1 << t for t in combo)
        for combo in itertools.combinations(range(TILES), INT4_TILES)
    ]
    if limit_masks is not None:
        masks = masks[:limit_masks]
    counts = {
        "masks": 0,
        "groups": 0,
        "channels_vectorized": 0,
        "channels_scalar": 0,
    }
    failures = {"mask": 0, "group": 0, "channel": 0}
    per_mask = []

    for mask in masks:
        counts["masks"] += 1
        mask_fail = 0
        try:
            validate_mask(mask)
        except Exception:
            mask_fail += 1
        # Invalid popcount masks must be rejected.
        for bad_mask in (0, 0xFFFF, 0x111):
            try:
                validate_mask(bad_mask)
                mask_fail += 1
            except (ValueError, TypeError):
                pass

        widths, starts = oracle_group_layout(mask)
        cand_b, cand_start = _candidate_vectors(mask)
        group_fail = 0
        # Vector candidate vs oracle for all 512 groups.
        if not (cand_b == widths).all() or not (cand_start == starts).all():
            group_fail += 1
        # Scalar group_address vs oracle for all 512 groups.
        for r in range(PAGE_SIZE):
            for c in range(GROUPS_PER_ROW):
                counts["groups"] += 1
                addr = group_address(mask, 0, r, c * 32)
                if addr.bits != int(widths[r, c]) or addr.start != int(starts[r, c]):
                    group_fail += 1
                if addr.group != r * GROUPS_PER_ROW + c:
                    group_fail += 1
                if addr.tile != 4 * (r // 32) + c:
                    group_fail += 1

        # Channel word/shift for all 32 channels inside every group, vectorized.
        i_vec = np.arange(32, dtype=np.int32)[None, None, :]
        b4 = widths[:, :, None]
        oracle_word = starts[:, :, None] + (i_vec & (b4 - 1))
        oracle_shift = (i_vec // b4) * b4
        cand_word = cand_start[:, :, None] + (i_vec & (cand_b[:, :, None] - 1))
        cand_shift = (i_vec // cand_b[:, :, None]) * cand_b[:, :, None]
        channel_fail = 0
        if not (cand_word == oracle_word).all() or not (cand_shift == oracle_shift).all():
            channel_fail += 1
        if not ((oracle_word >= 0).all() and (oracle_word < WORDS_PER_HEAD).all()):
            channel_fail += 1
        if not ((oracle_shift >= 0).all() and (oracle_shift < 32).all()):
            channel_fail += 1
        counts["channels_vectorized"] += int(oracle_word.size)

        # Scalar channel_location for all 32 channels of a deterministic group sample per mask.
        sample_groups = [(0, 0), (0, 3), (31, 1), (32, 2), (63, 3), (64, 0),
                         (95, 1), (96, 2), (127, 3)]
        for r, c in sample_groups:
            for i in range(32):
                counts["channels_scalar"] += 1
                loc = channel_location(mask, 0, r, c * 32 + i)
                if loc.word != int(oracle_word[r, c, i]) or loc.shift != int(oracle_shift[r, c, i]):
                    channel_fail += 1

        failures["mask"] += mask_fail
        failures["group"] += group_fail
        failures["channel"] += channel_fail
        per_mask.append({
            "mask": mask,
            "groups": PAGE_SIZE * GROUPS_PER_ROW,
            "channels": CHANNELS_PER_HEAD,
            "fail_mask": mask_fail,
            "fail_group": group_fail,
            "fail_channel": channel_fail,
        })

    return {"counts": counts, "failures": failures, "per_mask": per_mask}


def check_invalid_inputs() -> dict:
    from runtime_work.kvguard.v_layout import read_signed_int16_as_16bit, unsigned_from_int16

    bad_masks = (0, 0xFFFF, 0x111, 1 << 16, -1)
    invalid = {
        "mask_expected": len(bad_masks),
        "mask_rejected": 0,
        "index_expected": 5,
        "index_rejected": 0,
    }
    valid = 0x1111
    for bad_mask in bad_masks:
        try:
            validate_mask(bad_mask)
        except (ValueError, TypeError):
            invalid["mask_rejected"] += 1
    for h, r, d in ((-1, 0, 0), (0, -1, 0), (0, 128, 0), (0, 0, 128), (0, 0, -1)):
        try:
            group_address(valid, h, r, d)
        except (ValueError, TypeError):
            invalid["index_rejected"] += 1
    assert unsigned_from_int16(-1) == 0xFFFF
    assert unsigned_from_int16(-32768) == 0x8000
    assert unsigned_from_int16(32767) == 0x7FFF
    assert read_signed_int16_as_16bit(-1) == -1
    return invalid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit-masks", type=int, default=None)
    args = parser.parse_args(argv)
    result = check(limit_masks=args.limit_masks)
    result["invalid"] = check_invalid_inputs()
    addr = group_address(0x1111, 0, 1, 32)
    result["hand_samples"] = {
        "mask": "0x1111",
        "h0_r1_d32": {
            "bits": addr.bits,
            "start": addr.start,
            "word": addr.word,
            "shift": addr.shift,
        },
        "first_row_words": 4 + 2 + 2 + 2,
        "second_row_d32_start": 14,
        "index_mib_old_272x32x8": 272 * 32 * 8 * 1536 / 2**20,
        "index_mib_new_272x32x8": 272 * 32 * 8 * 2 / 2**20,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "counts": result["counts"],
        "failures": result["failures"],
        "invalid": result["invalid"],
        "hand_samples": result["hand_samples"],
        "output": str(out),
    }, ensure_ascii=False))
    ok = all(v == 0 for v in result["failures"].values())
    ok = ok and result["invalid"]["mask_rejected"] == result["invalid"]["mask_expected"]
    ok = ok and result["invalid"]["index_rejected"] == result["invalid"]["index_expected"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
