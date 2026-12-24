"""T21 CPU tests: workload generation, metric acceptance, SLO freeze, 5-round comparison, loadgen."""
from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from runtime_work.bench.loadgen import run_load, simulated_policy_rounds
from runtime_work.bench.summary import (
    NA,
    compute_metrics,
    freeze_slo,
    load_slo,
    p99,
    paired_policy_comparison,
    write_summary_csv,
)
from runtime_work.bench.workload import SCENARIOS, generate_workload, workload_digest
from runtime_work.kvguard.serve.bridge import WorkerBridge
from runtime_work.kvguard.serve.server import create_app

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"


def test_cpu_workload_generation_fixed_seed_and_sizes(tmp_path):
    for scenario in SCENARIOS:
        rows = generate_workload(scenario, seed=7)
        again = generate_workload(scenario, seed=7)
        assert rows == again
        assert workload_digest(rows) == workload_digest(again)
        assert all(r["prompt_len"] == len(r["prompt_fixture"].encode()) for r in rows)
        assert all(r["arrival_ns"] >= 0 and r["max_new"] >= 1 for r in rows)
    conflict = generate_workload("refresh_conflict", seed=0)
    assert [(r["rid"], r["prompt_len"], r["max_new"]) for r in conflict] == [
        ("A", 2080, 769), ("B", 2207, 769)]
    capacity = [r["prompt_len"] for r in generate_workload("capacity", seed=0)]
    assert capacity == [8224, 16416, 32800]
    jitter = generate_workload("short", seed=1, jitter_ns=1_000_000)
    assert jitter != generate_workload("short", seed=2, jitter_ns=1_000_000)
    out = tmp_path / "workload.jsonl"
    generate_workload("short", seed=0, output_path=out)
    assert len([l for l in out.read_text().splitlines() if l.strip()]) == 4
    with pytest.raises(ValueError):
        generate_workload("unknown")


def test_cpu_handcrafted_metric_acceptance_and_p99_insufficient(tmp_path):
    ms = 1_000_000
    rec = {
        "rid": "r1", "arrival_ns": 0, "planned_send_ns": 0, "actual_send_ns": 0,
        "event_times_ns": [20 * ms, 30 * ms, 50 * ms], "outputs": 3,
        "status": 200, "finish_reason": "length", "success": True,
        "completion_ns": 50 * ms,
    }
    m = compute_metrics([rec])
    assert m["ttft_s"] == pytest.approx(0.020)
    assert m["tpot_s"] == pytest.approx(0.015)
    assert m["itl_intervals_s"] == pytest.approx([0.010, 0.020])
    assert m["itl_s"] == pytest.approx(0.015)
    assert m["worst_itl_s"] == pytest.approx(0.020)
    assert m["p99_insufficient"] is True and m["p99_samples"] == 2

    # 4 requests inside a 2 second window, only 2 satisfy SLO -> goodput = 1 req/s.
    slo = {"ttft_s": 0.030, "tpot_s": 0.020, "itl_max_s": 0.020}
    records = []
    for i in range(4):
        good = i < 2
        records.append({
            "rid": f"q{i}", "arrival_ns": (i * 100) * ms,
            "planned_send_ns": (i * 100) * ms, "actual_send_ns": (i * 100) * ms,
            "event_times_ns": [(i * 100 + 10) * ms, (i * 100 + (12 if good else 60)) * ms],
            "outputs": 2, "status": 200, "finish_reason": "length", "success": True,
            "completion_ns": (i * 100 + 80) * ms,
        })
    m2 = compute_metrics(records, slo=slo, window_start_ns=0, window_end_ns=2_000 * ms)
    assert m2["goodput_req_s"] == pytest.approx(1.0)
    assert m2["success_count"] == 4 and m2["slo_met_count"] == 2
    assert m2["output_throughput_tok_s"] == pytest.approx(4.0)
    assert m2["window_s"] == pytest.approx(2.0)

    # Rejections/failures are counted separately; zero success yields N/A not fake zero latency.
    rejected = {"rid": "bad", "arrival_ns": 0, "planned_send_ns": 0, "actual_send_ns": 0,
                "event_times_ns": [], "outputs": 0, "status": 429, "success": False,
                "finish_reason": None, "rejected": True, "completion_ns": 1 * ms}
    m3 = compute_metrics([rejected], window_start_ns=0, window_end_ns=1_000 * ms)
    assert m3["ttft_s"] == NA and m3["tpot_s"] == NA and m3["p99_itl_s"] == NA
    assert m3["rejected"] == 1 and m3["failures"] == 1
    assert m3["goodput_req_s"] == 0.0 and p99([])["p99"] is None
    assert compute_metrics([])["goodput_req_s"] == 0.0
    # p99 uses ceil(0.99N)-1 only with >=100 samples.
    vals = list(range(1, 101))
    res = p99(vals)
    assert res["insufficient"] is False and res["p99"] == 99
    csv_path = write_summary_csv([rec], tmp_path / "summary.csv")
    assert "ttft_s" in csv_path.read_text()


def test_cpu_slo_freeze_and_five_round_paired_comparison(tmp_path):
    baseline = [
        {"ttft_s": 0.02, "tpot_s": 0.015, "worst_itl_s": 0.02},
        {"ttft_s": 0.03, "tpot_s": 0.018, "worst_itl_s": 0.025},
        {"ttft_s": 0.025, "tpot_s": 0.016, "worst_itl_s": 0.022},
    ]
    frozen = freeze_slo(baseline, tmp_path / "slo.json")
    assert frozen["frozen"] and frozen["experimental"] and frozen["based_on_runs"] == 3
    loaded = load_slo(tmp_path / "slo.json")
    assert loaded["ttft_s"] >= max(x["ttft_s"] for x in baseline)
    broken = tmp_path / "broken_slo.json"
    data = dict(frozen)
    data.pop("frozen")
    broken.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_slo(broken)

    policies = ["fifo", "token_budget", "aware"]
    rounds = []
    for r in range(5):
        order = policies[r % 3:] + policies[:r % 3]
        results = {}
        for j, name in enumerate(order):
            results[name] = {"ttft_s": 0.01 + 0.001 * r + 0.002 * j,
                             "goodput_req_s": 10.0 + 0.1 * r}
        rounds.append({"round": r, "order": order, "results": results})
    comp = paired_policy_comparison(rounds, "fifo", "aware", "ttft_s")
    assert comp["samples"] == 5
    assert len(comp["paired_diffs"]) == 5
    assert comp["baseline_range"][0] <= comp["baseline_median"] <= comp["baseline_range"][1]
    assert comp["paired_diff_range"][0] <= comp["paired_diff_median"] <= comp["paired_diff_range"][1]
    assert comp["round_orders"][0] != comp["round_orders"][1]
    with pytest.raises(ValueError):
        paired_policy_comparison(rounds[:4], "fifo", "aware", "ttft_s")
    # Simulated 5-round policy comparison runs on same trajectory with rotation.
    rows = [{"rid": f"s{i}", "prompt_fixture": "p" * 40, "prompt_len": 40,
             "max_new": 4, "arrival_ns": i * 2} for i in range(2)]
    sim_rounds = simulated_policy_rounds(rows, rounds=5)
    assert len(sim_rounds) == 5
    assert all(round_["results"]["aware"]["simulated"] for round_ in sim_rounds)
    sim_comp = paired_policy_comparison(sim_rounds, "fifo", "aware", "goodput_req_per_s")
    assert sim_comp["samples"] == 5 and sim_comp["metric"] == "goodput_req_per_s"


def test_cpu_http_wallclock_open_loop_loadgen():
    async def _run():
        bridge = WorkerBridge(model_name=MODEL, max_context=2000, queue_limit=4,
                              output_queue_size=8, slow_timeout_s=0.5)
        app = create_app(bridge)
        async with TestClient(TestServer(app, host="127.0.0.1")) as tc:
            base = str(tc.make_url("")).rstrip("/")
            rows = [
                {"rid": "w0", "prompt_fixture": "x" * 40, "prompt_len": 40,
                 "max_new": 3, "arrival_ns": 0},
                {"rid": "w1", "prompt_fixture": "y" * 40, "prompt_len": 40,
                 "max_new": 3, "arrival_ns": 25_000_000},
            ]
            result = await run_load(base, rows, model=MODEL, max_concurrency=2,
                                    request_timeout_s=10.0)
            assert result["open_loop"] is True and result["simulated_backend"] is True
            assert result["peak_concurrency"] >= 1
            assert len(result["records"]) == 2
            for rec in result["records"]:
                assert rec["status"] == 200 and rec["success"] is True
                assert rec["finish_reason"] == "length"
                assert rec["outputs"] == 3
                assert rec["actual_send_ns"] >= 0
                assert len(rec["event_times_ns"]) == 3
            metrics = compute_metrics(result["records"], window_start_ns=0,
                                      window_end_ns=result["wall_end_ns"])
            assert metrics["success_count"] == 2 and metrics["failures"] == 0
            assert metrics["ttft_s"] != NA and metrics["tpot_s"] != NA
            assert metrics["p99_insufficient"] is True

    asyncio.run(_run())
