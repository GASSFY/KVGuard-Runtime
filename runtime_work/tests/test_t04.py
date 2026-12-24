"""T04 CPU tests: timeline events, GPU batch timings, first-error compare, profile modes."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from runtime_work.bench.profile import profile_sequence
from runtime_work.kvguard.compare import (
    compare_records,
    compare_values,
    freeze_thresholds,
    load_thresholds,
)
from runtime_work.kvguard.trace import TraceRecorder


class FakeClock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 10
        return self.now


class FakeGpuEvent:
    def __init__(self, ms):
        self.ms = ms

    def elapsed_time(self, other):
        return self.ms - other.ms


def test_cpu_trace_fields_pairs_and_gpu_batch(tmp_path):
    clock = FakeClock()
    syncs = []
    rec = TraceRecorder("runA", mode="diagnostic", clock_ns=clock,
                        gpu_sync=lambda: syncs.append(1))
    phases = ["arrival", "admit", "prefill", "decode", "seal", "map",
              "pack_group", "commit", "free", "finish"]
    for i, phase in enumerate(phases):
        rec.record(request="r1", phase=phase, slot=0, generation=1, step=i, L=32 + i,
                   stream="cpu", pair_id=f"p{i}" if i % 2 == 0 else None,
                   bytes_delta=(-16 if phase == "free" else 16))
    rec.diagnostic_sync()
    assert len(syncs) == 1 and rec.sync_calls == 1 and rec.sync_overhead_ns > 0
    rec.add_gpu_pair(
        {"request": "r1", "phase": "decode", "slot": 0, "generation": 1,
         "step": 3, "L": 35, "pair_id": "gpu_pair"},
        FakeGpuEvent(1.0), FakeGpuEvent(3.5),
    )
    rows = rec.flush_gpu_events()
    assert rows[0]["gpu_ms"] == pytest.approx(2.5)
    gpu_event = rec.events[-1]
    assert gpu_event.gpu_ms == pytest.approx(2.5)
    assert gpu_event.monotonic_ns % 10 == 0  # CPU clock untouched by GPU elapsed time

    out = rec.write_jsonl(tmp_path / "events.jsonl")
    loaded = TraceRecorder.load_jsonl(out)
    assert len(loaded) == len(phases) + 1
    required = {"run", "request", "slot", "generation", "step", "L", "phase",
                "stream", "monotonic_ns", "pair_id", "bytes_delta"}
    assert all(required <= set(row) for row in loaded)
    assert loaded[0]["monotonic_ns"] < loaded[1]["monotonic_ns"]

    with pytest.raises(ValueError):
        rec.record(request="r1", phase="not_a_phase")
    with pytest.raises(ValueError):
        rec.add_gpu_pair({"gpu_ms": 1.0}, FakeGpuEvent(0), FakeGpuEvent(1))

    fast = TraceRecorder("runB", mode="throughput", clock_ns=FakeClock(),
                         gpu_sync=lambda: syncs.append(2))
    with pytest.raises(RuntimeError):
        fast.diagnostic_sync()
    fast.record(request="r1", phase="decode", step=0, L=33)
    fast.boundary_sync()
    assert fast.sync_calls == 1


def _reference_records():
    rng = np.random.default_rng(11)
    records = []
    for step in range(2):
        for layer in range(2):
            codes = rng.integers(0, 4, size=(2, 32), dtype=np.int16)
            offsets = rng.integers(0, 16, size=(2, 32), dtype=np.int32)
            reconstruct = rng.standard_normal((2, 32)).astype(np.float32)
            attention = rng.standard_normal((4, 16)).astype(np.float32)
            logits = rng.standard_normal(6).astype(np.float32)
            tag = "first" if step == 0 else ("refresh_before" if step == 1 else "last")
            for stage, value in (("codes", codes), ("offsets", offsets),
                                 ("reconstruct", reconstruct), ("attention", attention),
                                 ("logits", logits)):
                records.append({"stage": stage, "layer": layer, "step": step,
                                "tag": tag, "value": value})
        records.append({"stage": "token_id", "layer": -1, "step": step,
                        "tag": "first" if step == 0 else "last",
                        "value": np.asarray(3 + step, dtype=np.int64)})
    return records


def test_cpu_compare_locates_offset_token_and_layer_logits(tmp_path):
    ref = _reference_records()
    cand = copy.deepcopy(ref)
    ok = compare_records(ref, cand)
    assert ok["ok"] is True and ok["checked"] == len(ref)

    # Perturb one offset pair.
    bad_offset = copy.deepcopy(ref)
    for rec in bad_offset:
        if rec["stage"] == "offsets" and rec["layer"] == 1 and rec["step"] == 0:
            rec["value"] = rec["value"].copy()
            rec["value"][1, 2] += 1
    res = compare_records(ref, bad_offset, out_dir=tmp_path / "offset")
    assert res["ok"] is False
    ff = res["first_failure"]
    assert (ff["stage"], ff["layer"], ff["step"]) == ("offsets", 1, 0)
    assert ff["stats"]["worst_coord"] == [1, 2]
    assert (tmp_path / "offset/first_failure.npz").exists()
    assert (tmp_path / "offset/first_failure.json").exists()
    saved = np.load(tmp_path / "offset/first_failure.npz")
    assert saved["reference"].shape == (2, 32)

    # Perturb one token position at step 1.
    bad_token = copy.deepcopy(ref)
    for rec in bad_token:
        if rec["stage"] == "token_id" and rec["step"] == 1:
            rec["value"] = np.asarray(int(rec["value"]) + 1, dtype=np.int64)
    res = compare_records(ref, bad_token)
    assert res["ok"] is False
    ff = res["first_failure"]
    assert (ff["stage"], ff["step"]) == ("token_id", 1)

    # Perturb one layer's logits at step 1.
    bad_logits = copy.deepcopy(ref)
    for rec in bad_logits:
        if rec["stage"] == "logits" and rec["layer"] == 0 and rec["step"] == 1:
            rec["value"] = rec["value"].copy()
            rec["value"][4] += 2.0
    res = compare_records(ref, bad_logits)
    ff = res["first_failure"]
    assert (ff["stage"], ff["layer"], ff["step"]) == ("logits", 0, 1)
    assert ff["stats"]["worst_coord"] == [4]

    # Missing / extra keys fail explicitly.
    missing = copy.deepcopy(ref[:-1])
    assert compare_records(ref, missing)["first_failure"]["reason"] == "missing_candidate_key"
    extra = copy.deepcopy(ref)
    extra.append({"stage": "token_id", "layer": -1, "step": 9, "tag": "extra",
                  "value": np.asarray(0, dtype=np.int64)})
    assert compare_records(ref, extra)["first_failure"]["reason"] == "unexpected_candidate_key"


def test_cpu_compare_tolerance_nan_and_frozen_thresholds(tmp_path):
    ref = np.array([[1.0, 2.0]], dtype=np.float32)
    within = compare_values("attention", ref, ref + 0.001, {"atol": 0.005, "rtol": 0.01})
    assert within["ok"] is True
    outside = compare_values("attention", ref, ref + 0.02, {"atol": 0.005, "rtol": 0.01})
    assert outside["ok"] is False and outside["reason"] == "tolerance_exceeded"
    nan = ref.copy()
    nan[0, 1] = np.nan
    bad = compare_values("attention", ref, nan, {"atol": 0.005, "rtol": 0.01})
    assert bad["ok"] is False and bad["reason"] == "nonfinite"
    exact = compare_values("codes", np.array([1, 2]), np.array([1, 3]), {"exact": True})
    assert exact["ok"] is False and exact["reason"] == "exact_mismatch"

    samples = {
        "attention": [ref, ref + 0.001, ref - 0.0005],
        "logits": [np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])],
    }
    frozen = freeze_thresholds(samples, tmp_path / "thresholds.json")
    assert frozen["attention"]["frozen"] and frozen["attention"]["based_on_runs"] == 3
    assert frozen["attention"]["atol"] >= frozen["attention"]["noise_max_abs"]
    loaded = load_thresholds(tmp_path / "thresholds.json")
    assert loaded["logits"]["noise_max_abs"] == 0.0
    broken = dict(frozen["attention"])
    broken.pop("frozen")
    (tmp_path / "broken.json").write_text(json.dumps({"attention": broken}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(tmp_path / "broken.json")


def test_cpu_diagnostic_vs_throughput_profile_modes():
    diag = profile_sequence(["a", "b", "c"], mode="diagnostic", clock_ns=FakeClock(),
                            gpu_sync=lambda: None, step_costs_ns=0)
    thr = profile_sequence(["a", "b", "c"], mode="throughput", clock_ns=FakeClock(),
                           gpu_sync=lambda: None, step_costs_ns=0)
    assert diag["sync_calls"] == 2 * 3
    assert thr["sync_calls"] == 2
    assert diag["sync_overhead_ns"] > 0 and thr["sync_overhead_ns"] > 0
    assert [s["name"] for s in diag["segments"]] == ["a", "b", "c"]
    assert all("wall_ns" in seg for seg in diag["segments"])
    with pytest.raises(ValueError):
        profile_sequence(["a"], mode="invalid")
