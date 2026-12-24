"""T01 CPU tests: pure positions vs calibration_pages, refresh semantics and reference."""
from __future__ import annotations

import numpy as np
import torch

from bench.efficiency.policy_bridge import calibration_pages, quantize_values
from cot_kvguard.cot_kvguard import precompute_wo_sorted_blocks
from runtime_work.kvguard.policy import policy_from_tensor, tensor_digest
from runtime_work.kvguard.positions import (
    boundary,
    is_seal,
    layout,
    next_write,
    output_tokens,
    validate_max_new,
    validate_prompt_length,
)
from runtime_work.tests.reference import build_reference

TABLE = {
    32: (0, 0, 544, 512),
    101: (0, 69, 544, 443),
    159: (0, 127, 544, 385),
    160: (1, 0, 672, 512),
    2080: (16, 0, 2592, 512),
    2207: (16, 127, 2592, 385),
    2208: (17, 0, 2720, 512),
}


def test_cpu_tables_and_exhaustive_boundaries():
    for P, (full, tail, refresh_total, need_kv) in TABLE.items():
        lay = layout(P)
        assert (lay.full, lay.tail) == (full, tail)
        assert boundary(P) == refresh_total
        assert boundary(P) - P == need_kv
        assert boundary(P) == 32 + 128 * calibration_pages(P)
        assert (boundary(P) - 32) % 128 == 0

    for P in range(32, 4097):
        b = boundary(P)
        need = b - P
        assert 385 <= need <= 512, (P, need)
        assert (b - 32) % 128 == 0
        assert b == 32 + 128 * calibration_pages(P)
        lay = layout(P)
        assert lay.full * 128 + lay.tail == P - 32

    for bad in (31, 0, -1):
        try:
            validate_prompt_length(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted prompt_len={bad}")
        try:
            boundary(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted boundary({bad})")
    try:
        validate_max_new(0)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted max_new=0")
    assert output_tokens(0) == 1
    assert output_tokens(384) == 385
    assert is_seal(32) is False
    assert is_seal(160) is True
    assert is_seal(159) is False
    assert is_seal(129) is False


def test_cpu_trace_32_through_refresh():
    # The hand-checked P=2207 case from the manual.
    step = next_write(2207)
    assert step.write_position == 2207
    assert step.tail_slot == 159
    assert step.visible == 2208
    assert step.read_packed_pages == 16
    assert step.seals_page is True
    assert step.sealed_page == 16
    assert layout(step.end) == layout(2208)
    assert (layout(step.end).full, layout(step.end).tail) == (17, 0)

    # Walk the emitted trajectory around boundary for P=32 and P=2207.
    for P in (32, 33, 101, 159, 160, 161, 2080, 2207, 2208):
        b = boundary(P)
        prev = next_write(b - 1)
        assert prev.end == b
        assert prev.seals_page is True
        assert prev.sealed_page == calibration_pages(P) - 1
        at = next_write(b)
        assert at.seals_page is False
        assert at.read_packed_pages == calibration_pages(P)
        assert at.tail_slot == 32
        after = next_write(b + 1)
        assert after.read_packed_pages == calibration_pages(P)


def _check_reference_for(P: int, cache: dict) -> dict:
    b = boundary(P)
    p_cal = max(0, (max(0, P - 32) + 512) // 128 - 1)
    assert cache["p_cal"] == p_cal
    pages = cache["pages"]
    assert [page["page"] for page in pages] == list(range(len(pages)))
    ends = [page["end"] for page in pages]
    assert ends[0] == 160 and all((end - 32) % 128 == 0 for end in ends)
    assert b in ends

    map_pages = [page for page in pages if page["map_present"]]
    assert map_pages[0]["end"] == b
    assert map_pages[0]["page"] == p_cal
    assert all(not page["map_present"] for page in pages[:p_cal])
    assert all(page["map_present"] for page in pages[p_cal:])
    assert len({page["map_sha256"] for page in map_pages}) == 1
    assert cache["levels"] is not None
    assert cache["levels"].shape == (2, 2, 128)

    # Policy adapter forwards original bridge functions with the same alpha/prior digest.
    policy = policy_from_tensor(cache["prior"], alpha=cache["alpha"])
    assert policy.prior_sha256 == tensor_digest(cache["prior"])
    assert policy.k_target_bits == 2.453125
    assert policy.v_target_bits == 2.5
    assert policy.calibration_pages(P) == calibration_pages(P)
    reference_levels = policy.levels_from_cache(
        cache["q_abs"],
        cache["source_keys"][:, :, :b],
        cache["prior"],
    )
    np.testing.assert_array_equal(cache["levels"], reference_levels)

    # V reconstruction for complete pages matches quantize_values exactly.
    blocks = precompute_wo_sorted_blocks(cache["norms"])
    staged = quantize_values(cache["source_values"][:, :, 32:b], cache["norms"], blocks)
    for page in range(p_cal + 1):
        sl = slice(128 * page, 128 * (page + 1))
        got = torch.stack([x[0] for x in cache["pages"][page]["v_slices"]])
        assert torch.equal(got, staged[:, :, sl]), (P, page)

    return {
        "prompt": P,
        "boundary": b,
        "p_cal": p_cal,
        "pages": len(pages),
        "map_sha": map_pages[0]["map_sha256"][:16],
    }


def test_cpu_reference_policy_refresh_semantics():
    torch.set_num_threads(1)
    rows = []
    for P in (32, 33, 101, 159, 160, 161, 2080, 2207, 2208):
        cache = build_reference(P)
        rows.append(_check_reference_for(P, cache))
    assert len(rows) == 9
    print("T01 reference rows:", rows)
