"""T19 CPU tests: protocol/incremental decoding, aiohttp server streaming, cancel/slow/shutdown."""
from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from runtime_work.bench.client import LocalClient
from runtime_work.kvguard.serve.bridge import WorkerBridge
from runtime_work.kvguard.serve.protocol import (
    IncrementalDecoder,
    ProtocolError,
    ByteTokenizer,
    sse_line,
    validate_completion_body,
)
from runtime_work.kvguard.serve.server import create_app

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"


def test_cpu_protocol_validation_and_incremental_decoding():
    tok = ByteTokenizer()
    ok = validate_completion_body(
        json.dumps({"model": MODEL, "prompt": "x" * 40, "max_tokens": 4}).encode(),
        model_name=MODEL, tokenizer=tok, max_context=100,
    )
    assert ok.max_tokens == 4 and ok.stream is False and ok.temperature == 0.0
    bad_cases = [
        (b"not json", 400),
        (json.dumps({"prompt": "x", "max_tokens": 1}).encode(), 400),
        (json.dumps({"model": "other", "prompt": "x", "max_tokens": 1}).encode(), 400),
        (json.dumps({"model": MODEL, "prompt": "", "max_tokens": 1}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x", "max_tokens": 0}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x", "max_tokens": True}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x", "max_tokens": 1, "temperature": 0.5}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x", "max_tokens": 1, "stream": "yes"}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x", "max_tokens": 1, "n": 2}).encode(), 422),
        (json.dumps({"model": MODEL, "prompt": "x" * 40, "max_tokens": 80}).encode(), 413),
    ]
    for body, status in bad_cases:
        with pytest.raises(ProtocolError) as info:
            validate_completion_body(body, model_name=MODEL, tokenizer=tok, max_context=100)
        assert info.value.status == status

    # Multi-byte character split across three token chunks: first two deltas are empty.
    dec = IncrementalDecoder()
    deltas = [dec.feed(b"\xe4"), dec.feed(b"\xbd"), dec.feed(b"\xa0"), dec.feed(b"!")]
    assert deltas == ["", "", "你", "!"]
    assert "".join(deltas) == dec.text == "你!"
    assert sse_line("[DONE]") == b"data: [DONE]\n\n"
    payload = json.loads(sse_line({"id": "x", "choices": [{"text": "a", "finish_reason": None}]})[6:].decode())
    assert payload["id"] == "x"


async def _with_server(bridge, fn):
    app = create_app(bridge)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
        return await fn(client)


def test_cpu_streaming_equals_non_streaming_and_invalid_params():
    async def _run():
        bridge = WorkerBridge(model_name=MODEL, max_context=2000, queue_limit=4,
                              output_queue_size=8, slow_timeout_s=0.5)
        app = create_app(bridge)
        server = TestServer(app, host="127.0.0.1")
        async with TestClient(server) as tc:
            client = LocalClient(str(tc.make_url("")).rstrip("/"))
            await scenario_impl(client)

    async def scenario_impl(client):
        prompt = "p" * 40
        non_stream = await client.complete(prompt, model=MODEL, max_tokens=5, stream=False)
        assert non_stream["status"] == 200, non_stream
        body = non_stream["json"]
        text = body["choices"][0]["text"]
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["usage"]["completion_tokens"] == 5
        assert len(text) == 5
        assert non_stream["request_id"]
        stream = await client.complete(prompt, model=MODEL, max_tokens=5, stream=True)
        assert stream["status"] == 200
        deltas = [e["choices"][0]["text"] for e in stream["events"]
                  if e["choices"][0]["finish_reason"] is None]
        assert all(d for d in deltas)
        assert "".join(e["choices"][0]["text"] for e in stream["events"]) == text
        assert stream["events"][-1]["choices"][0]["finish_reason"] == "length"
        bad = await client.complete(prompt, model=MODEL, max_tokens=0)
        assert bad["status"] == 422
        too_big = await client.complete(prompt, model=MODEL, max_tokens=1990)
        assert too_big["status"] == 413
        health = await client.health()
        assert health["status"] == 200 and health["json"]["status"] == "ok"
        status, metrics_text = await client.metrics()
        assert status == 200 and "kvguard_requests_total" in metrics_text
        r1 = await client.cancel("unknown-request")
        r2 = await client.cancel("unknown-request")
        assert r1["status"] == 200 and r1["json"]["cancelled"] is False
        assert r2["json"]["cancelled"] is False

    asyncio.run(_run())


def test_cpu_queue_limit_cancel_slow_consumer_and_shutdown_mid_request():
    bridge = WorkerBridge(model_name=MODEL, max_context=4000, queue_limit=2,
                          output_queue_size=1, slow_timeout_s=0.05)
    bridge.start()
    # Fill output queue and do not consume: slow consumer gets cancelled while another progresses.
    h_slow = bridge.submit("slow", prompt_tokens=40, max_tokens=30)
    h_fast = bridge.submit("fast", prompt_tokens=40, max_tokens=4)
    # Queue limit reached: third request rejected 429.
    with pytest.raises(Exception) as info:
        bridge.submit("third", prompt_tokens=40, max_tokens=1)
    assert getattr(info.value, "status", None) == 429
    # Fast consumer drains.
    fast_chunks = []
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0:
        try:
            kind, payload = h_fast.out_q.get(timeout=0.05)
        except Exception:
            if h_fast.done:
                break
            continue
        if kind == "delta":
            fast_chunks.append(payload)
        elif kind == "end":
            break
    assert len(fast_chunks) == 4
    # Wait for slow consumer cancellation.
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0 and bridge.counters["slow_consumer"] == 0:
        time.sleep(0.01)
    assert bridge.counters["slow_consumer"] == 1
    assert h_slow.slow_consumer is True
    # Shutdown while a long request is still running cancels it and waits events.
    h_long = bridge.submit("inflight", prompt_tokens=40, max_tokens=50)
    bridge.shutdown(timeout=2.0)
    assert h_long.done is True
    assert h_long.finish_reason in ("shutdown", "cancelled")
    summary = bridge.summary()
    assert summary["state"] == "stopped"
    assert summary["active_requests"] == 0
    assert summary["pending_events"] == 0
    assert summary["slots_occupied"] == 0
    assert summary["counters"]["accepted"] == 3
    assert summary["counters"]["rejected"] >= 1
