"""T20 CPU tests: bounded metrics, accounting, failpoints, Chrome trace/HTML timeline."""
from __future__ import annotations

import json
import time

import pytest
import torch

from runtime_work.bench.faults import FailpointInjector, InjectedFault
from runtime_work.bench.timeline import (
    diagnose_reclaim_delay,
    events_to_chrome_trace,
    events_to_html,
    monitoring_overhead,
)
from runtime_work.kvguard.memory.device_pool import FixedSpecPool, PoolSpec, seal_pages_atomic
from runtime_work.kvguard.memory.pool import BlockPool
from runtime_work.kvguard.memory.retire import RetireQueue
from runtime_work.kvguard.metrics import (
    AccountingError,
    MetricsRegistry,
    verify_end_state,
    verify_request_accounting,
)
from runtime_work.kvguard.serve.bridge import WorkerBridge

SPEC = PoolSpec(name="vc", shape_per_page=(4,), dtype="int32")


def _ev(request, phase, t, **extra):
    row = {"run": "r", "request": request, "slot": 0, "generation": 1, "step": 0,
           "L": 32, "phase": phase, "stream": "fake", "monotonic_ns": t,
           "pair_id": None, "bytes_delta": 0}
    row.update(extra)
    return row


def test_cpu_metrics_labels_histograms_prometheus_and_accounting():
    m = MetricsRegistry()
    m.inc("kvguard_requests_total", event="received")
    m.inc("kvguard_requests_total", event="completed")
    m.inc("kvguard_requests_total", event="rejected", reason="queue_full")
    m.set_gauge("kvguard_pool_bytes", 1024, pool="vc")
    m.set_gauge("kvguard_staging_bytes", 2048)
    m.observe("kvguard_ttft_seconds", 0.02)
    m.observe("kvguard_itl_seconds", 0.004)
    m.observe("kvguard_step_seconds", 0.0005)
    snap = m.snapshot()
    assert snap["counters"]['kvguard_requests_total{event="received"}'] == 1
    assert snap["histograms"]['kvguard_ttft_seconds']["count"] == 1
    text = m.prometheus_text()
    assert "# TYPE kvguard_requests_total counter" in text
    assert 'kvguard_pool_bytes{pool="vc"} 1024' in text
    assert "kvguard_ttft_seconds_bucket" in text and 'le="+Inf"' in text
    assert "kvguard_ttft_seconds_sum" in text

    with pytest.raises(ValueError):
        m.inc("kvguard_requests_total", event="received", request_id="r1")
    with pytest.raises(ValueError):
        m.inc("kvguard_requests_total", event="bogus")
    with pytest.raises(ValueError):
        m.set_gauge("kvguard_pool_bytes", 1, pool="not_a_pool")
    with pytest.raises(ValueError):
        m.observe("kvguard_step_seconds", -1)

    disabled = MetricsRegistry(enabled=False)
    disabled.inc("kvguard_requests_total", event="received")
    disabled.observe("kvguard_step_seconds", 0.01)
    assert disabled.dropped == 2 and disabled.prometheus_text() == ""

    verify_request_accounting(m, inflight=0)  # received=1 == completed=1; rejected separate
    m2 = MetricsRegistry()
    for event in ("received", "received", "completed"):
        m2.inc("kvguard_requests_total", event=event)
    verify_request_accounting(m2, inflight=1)
    with pytest.raises(AccountingError):
        verify_request_accounting(m2, inflight=0)
    with pytest.raises(AccountingError):
        verify_end_state(m2, inflight=1, retiring_slots=0, pool_current={"vc": 1},
                         pool_baseline={"vc": 1})
    m2.inc("kvguard_requests_total", event="completed")
    verify_end_state(m2, inflight=0, retiring_slots=0, pool_current={"vc": 4},
                     pool_baseline={"vc": 4})
    with pytest.raises(AccountingError):
        verify_end_state(m2, inflight=0, retiring_slots=0, pool_current={"vc": 5},
                         pool_baseline={"vc": 4})


def test_cpu_failpoints_reserve_write_publish_retire():
    for point in ("after_reserve", "during_write", "before_publish"):
        pool = FixedSpecPool(SPEC, 1, 1, 1, 2, device="cpu")
        data = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        inj = FailpointInjector()
        inj.arm(point)
        with pytest.raises(InjectedFault):
            seal_pages_atomic([(pool, 0, 0, 0, data)], failpoints=inj)
        assert inj.hit_count(point) == 1
        assert pool.table.lookup(0, 0, 0) == (-1, 0)
        assert pool.pending_count() == 0
        assert pool.blocks.counts()["FREE"] == 1
        # Failpoint is one-shot; retry succeeds.
        seal_pages_atomic([(pool, 0, 0, 0, data)], failpoints=inj)
        assert torch.equal(pool.read_page(0, 0, 0), data)
        assert inj.hit_count(point) == 1

    # after_old_retire fires after physical reclaim, one-shot.
    pool = BlockPool(1)
    retire = RetireQueue(pool)
    ref = pool.allocate_many(1, owner="a")[0]
    pool.release(ref, "a")

    class Ev:
        def query(self):
            return True

    inj = FailpointInjector()
    inj.arm("after_old_retire")
    retire_arq = RetireQueue(pool, failpoints=inj)
    retire_arq.defer(ref, [Ev()])
    with pytest.raises(InjectedFault):
        retire_arq.poll()
    assert inj.hit_count("after_old_retire") == 1
    assert pool.counts()["FREE"] == 1
    assert retire_arq.poll() == 0  # one-shot, nothing left


def test_cpu_failpoints_bridge_output_and_shutdown_and_unhealthy():
    inj = FailpointInjector()
    inj.arm("output_send_interrupt")
    bridge = WorkerBridge(model_name="m", max_context=2000, queue_limit=2,
                          output_queue_size=4, slow_timeout_s=0.5, failpoints=inj)
    bridge.start()
    h = bridge.submit("r1", prompt_tokens=40, max_tokens=3, prompt_fixture="f1")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3 and not h.done:
        time.sleep(0.01)
    assert h.done and h.finish_reason == "error"
    assert inj.hit_count("output_send_interrupt") == 1
    assert bridge.injected_faults
    # Bridge metrics accounting holds and Prometheus text includes counters/histograms.
    summary = bridge.summary()
    assert summary["counters"]["accepted"] == 1
    assert summary["counters"]["failed"] == 1
    text = bridge.prometheus_text()
    assert 'kvguard_requests_total{event="received"} 1' in text
    assert 'kvguard_requests_total{event="failed",reason="error"} 1' in text
    inj.arm("before_worker_shutdown")
    bridge.shutdown(timeout=2.0)
    assert inj.hit_count("before_worker_shutdown") == 1
    assert summary["state"] in ("running", "stopped")
    assert bridge.summary()["state"] == "stopped"
    # Fatal worker error permanently stops admission.
    bridge.mark_unhealthy("gpu fatal")
    assert bridge.is_available() is False
    with pytest.raises(Exception) as info:
        bridge.submit("r2", prompt_tokens=40, max_tokens=1)
    assert getattr(info.value, "status", None) == 503


def test_cpu_timeline_chrome_html_and_delayed_reclaim_diagnosis(tmp_path):
    events = [
        _ev("R1", "arrival", 1000),
        _ev("R1", "admit", 1100, slot=0, generation=1),
        _ev("R1", "prefill", 1200, pair_id=1, bytes_delta=100, pool="workspace"),
        _ev("R1", "commit", 1600, pair_id=1, action_kind="PREFILL", L=32, bytes_delta=100),
        _ev("R1", "decode", 2000, pair_id=2, bytes_delta=64, pool="cache"),
        _ev("R1", "commit", 2100, pair_id=2, action_kind="DECODE", step=1, L=33, bytes_delta=64),
        _ev("R1", "cancel", 2200, reason="disconnect", page=7, ticket=42),
        _ev("R1", "retire_wait", 2300, reason="pending_event", page=7, ticket=42),
        _ev("R1", "free", 5000, slot=0, generation=1, page=7, ticket=42, bytes_delta=-64,
            pool="cache", reason="pending_event"),
        _ev("R2", "slow_consumer", 3000, reason="slow_consumer"),
        _ev("R2", "stale_callback", 3100, reason="old_generation", page=7, ticket=42),
        _ev("R2", "insufficient_memory", 3200, reason="memory_insufficient", page=7),
        _ev("R2", "duplicate_cancel", 3300, reason="duplicate_cancel"),
        _ev("R2", "decode", 3400, pair_id=3, bytes_delta=30, pool="cache"),
    ]
    plans = [{"round": 1, "actions": [{"request_id": "R1", "kind": "DECODE"}],
              "decisions": [
                  {"rid": "R1", "kind": "DECODE", "selected": True, "reason": "selected"},
                  {"rid": "R2", "kind": "REFRESH_GROUP", "selected": False,
                   "reason": "max_refresh_inflight"},
              ]}]
    trace = events_to_chrome_trace(events, tmp_path / "trace.json", mode="simulated",
                                   diagnostic_sync=True)
    assert trace["otherData"]["mode"] == "simulated" and trace["otherData"]["simulated"] is True
    assert trace["otherData"]["diagnostic_sync"] is True
    assert trace["otherData"]["pool_cumulative_bytes"]["cache"] == 30
    names = [e["name"] for e in trace["traceEvents"]]
    assert any(n.startswith("prefill:R1") for n in names)
    assert "mode_banner" in names and "pool_bytes_summary" in names
    dur_events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    assert any(str(e["args"]["pair_id"]) == "1" and e["dur"] == pytest.approx(0.4)
               for e in dur_events)

    diag = diagnose_reclaim_delay(events)
    assert diag["request"] == "R1" and diag["page"] == 7 and diag["ticket"] == 42
    assert diag["reason"] == "pending_event" and diag["delay_ns"] == 2800

    out_html = tmp_path / "timeline.html"
    events_to_html(events, out_html, title="T20", mode="simulated",
                   diagnostic_sync=True, loadtest=True, plans=plans, diagnosis=diag)
    text = out_html.read_text(encoding="utf-8")
    for token in ("R1", "R2", "slow_consumer", "stale_callback", "insufficient_memory",
                  "duplicate_cancel", "max_refresh_inflight", "diagnostic_sync=true",
                  "loadtest=true", "pending_event", "page", "ticket"):
        assert token in text
    empty_html = tmp_path / "empty.html"
    events_to_html([], empty_html, mode="simulated")
    assert "N/A" in empty_html.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        events_to_chrome_trace(events, tmp_path / "bad.json", mode="unknown")


def test_cpu_monitoring_overhead_reports_off_and_on():
    m = MetricsRegistry()

    def run_fn(enabled: bool):
        m.enabled = enabled
        for i in range(200):
            m.inc("kvguard_requests_total", event="received")
            m.observe("kvguard_step_seconds", 0.001)

    before = m.dropped
    result = monitoring_overhead(run_fn, repeats=3)
    assert len(result["off_ns"]) == 3 and len(result["on_ns"]) == 3
    assert result["off_median_ns"] > 0 and result["on_median_ns"] > 0
    assert m.dropped > before  # disabled run kept dropping samples
    assert "not GPU performance" in result["simulated_metric_warning"]
