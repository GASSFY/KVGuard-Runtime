"""T19 local async HTTP service (aiohttp) bound only to 127.0.0.1."""
from __future__ import annotations

import argparse
import asyncio
import json
import uuid

from aiohttp import web

from runtime_work.kvguard.serve.bridge import BridgeError, WorkerBridge
from runtime_work.kvguard.serve.protocol import (
    ProtocolError,
    chunk_payload,
    sse_line,
    validate_completion_body,
)

HOST = "127.0.0.1"


def _error(status: int, message: str, code: str, request_id: str | None = None) -> web.Response:
    body = {"error": {"message": message, "type": code}}
    headers = {"X-Request-ID": request_id} if request_id else {}
    return web.json_response(body, status=status, headers=headers)


def create_app(bridge: WorkerBridge, *, worker_timeout_s: float = 2.0) -> web.Application:
    app = web.Application(client_max_size=1 << 20)
    app["bridge"] = bridge
    app["worker_timeout_s"] = worker_timeout_s

    async def health(request):
        if not bridge.is_available():
            return web.json_response({"status": "unavailable", "worker": bridge.state}, status=503)
        return web.json_response({"status": "ok", "worker": "running",
                                  "model": bridge.model_name, "backend": bridge.backend})

    async def metrics(request):
        return web.Response(text=bridge.prometheus_text(), content_type="text/plain")

    async def completions(request):
        request_id = uuid.uuid4().hex
        try:
            raw = await request.read()
            req = validate_completion_body(
                raw, model_name=bridge.model_name, tokenizer=bridge.tokenizer,
                max_context=bridge.max_context,
            )
            prompt_tokens = bridge.tokenizer.count_tokens(req.prompt)
            import hashlib
            digest = hashlib.sha256(req.prompt.encode("utf-8")).hexdigest()[:16]
            handle = bridge.submit(request_id, prompt_tokens=prompt_tokens,
                                   max_tokens=req.max_tokens, stream=req.stream,
                                   prompt_fixture=digest, input_ids=req.prompt.encode() if bridge.backend == "tiny-packed" else None)
        except ProtocolError as exc:
            return _error(exc.status, exc.message, exc.code, request_id)
        except BridgeError as exc:
            return _error(exc.status, exc.message, exc.code, request_id)
        if req.stream:
            return await _stream_response(request, bridge, handle, request_id, prompt_tokens)
        return await _non_stream_response(bridge, handle, request_id, prompt_tokens)

    async def _read_next(handle, timeout_s: float):
        return await asyncio.to_thread(handle.out_q.get, True, timeout_s)

    async def _non_stream_response(bridge, handle, request_id, prompt_tokens):
        pieces = []
        finish_reason = "error"
        try:
            while True:
                kind, payload = await _read_next(handle, bridge.stop_drain_timeout_s)
                if kind == "delta":
                    pieces.append(payload)
                elif kind == "end":
                    finish_reason = payload
                    break
        except Exception:
            bridge.cancel(handle.id, "disconnect")
            return _error(503, "worker interrupted", "worker_unavailable", request_id)
        text = "".join(pieces)
        completion_tokens = len(pieces)
        return web.json_response({
            "id": request_id,
            "object": "text_completion",
            "model": bridge.model_name,
            "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }, headers={"X-Request-ID": request_id})

    async def _stream_response(request, bridge, handle, request_id, prompt_tokens):
        resp = web.StreamResponse(status=200, headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Request-ID": request_id,
        })
        await resp.prepare(request)
        try:
            while True:
                kind, payload = await _read_next(handle, bridge.stop_drain_timeout_s)
                if kind == "delta":
                    await resp.write(sse_line(chunk_payload(request_id, payload, None)))
                elif kind == "end":
                    await resp.write(sse_line(chunk_payload(request_id, "", payload)))
                    await resp.write(sse_line("[DONE]"))
                    break
            await resp.write_eof()
        except (ConnectionResetError, asyncio.CancelledError, Exception) as exc:
            bridge.cancel(handle.id, "disconnect")
            try:
                await resp.write(sse_line(chunk_payload(request_id, "", "error")))
                await resp.write(sse_line("[DONE]"))
            except Exception:
                pass
        return resp

    async def delete_request(request):
        rid = request.match_info.get("rid", "")
        cancelled = bridge.cancel(rid, "user_cancel")
        return web.json_response({"id": rid, "cancelled": bool(cancelled)},
                                 status=200)

    async def on_startup(app):
        bridge.start()

    async def on_shutdown(app):
        await asyncio.get_running_loop().run_in_executor(None, bridge.shutdown)

    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/completions", completions)
    app.router.add_delete("/requests/{rid}", delete_request)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--queue-limit", type=int, default=8)
    parser.add_argument("--backend", choices=("fake", "tiny-packed"), default="fake")
    args = parser.parse_args(argv)
    if args.backend == "tiny-packed":
        args.model = args.backend
    bridge = WorkerBridge(model_name=args.model, max_context=args.max_context,
                          queue_limit=args.queue_limit, backend=args.backend)
    app = create_app(bridge)
    web.run_app(app, host=HOST, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
