"""T19 request validation, SSE formatting and incremental text decoding."""
from __future__ import annotations

import json
from dataclasses import dataclass

SUPPORTED_FIELDS = {"model", "prompt", "max_tokens", "temperature", "stream"}


class ProtocolError(Exception):
    def __init__(self, status: int, message: str, code: str = "invalid_request"):
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class CompletionRequest:
    id: str
    prompt: str
    model: str
    max_tokens: int
    temperature: float
    stream: bool


class IncrementalDecoder:
    """Incremental UTF-8 decoder across token byte chunks; partial chars yield empty delta."""

    def __init__(self):
        self._pending = bytearray()
        self._text = ""
        self.tokens = 0

    def feed(self, chunk: bytes) -> str:
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError("token chunk must be bytes")
        self._pending.extend(chunk)
        self.tokens += 1
        out = []
        while self._pending:
            try:
                decoded = bytes(self._pending).decode("utf-8")
            except UnicodeDecodeError as exc:
                if exc.reason == "unexpected end of data":
                    break
                # Invalid byte sequence: emit replacement for the bad prefix and continue.
                bad_end = exc.start + 1
                out.append(bytes(self._pending[:bad_end]).decode("utf-8", errors="replace"))
                del self._pending[:bad_end]
                continue
            out.append(decoded)
            self._pending.clear()
            break
        delta = "".join(out)
        self._text += delta
        return delta

    def flush(self) -> str:
        if not self._pending:
            return ""
        tail = bytes(self._pending).decode("utf-8", errors="replace")
        self._pending.clear()
        self._text += tail
        return tail

    @property
    def text(self) -> str:
        return self._text


def sse_line(payload) -> bytes:
    if payload == "[DONE]":
        return b"data: [DONE]\n\n"
    return ("data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            + "\n\n").encode("utf-8")


def chunk_payload(request_id: str, text: str, finish_reason: str | None) -> dict:
    return {
        "id": request_id,
        "object": "text_completion",
        "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
    }


def validate_completion_body(raw_body: bytes, *, model_name: str, tokenizer,
                             max_context: int) -> CompletionRequest:
    if not isinstance(raw_body, (bytes, bytearray)) or not raw_body:
        raise ProtocolError(400, "empty request body", "invalid_body")
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        raise ProtocolError(400, "request body must be valid JSON", "invalid_json")
    if not isinstance(body, dict):
        raise ProtocolError(400, "request body must be a JSON object", "invalid_body")
    missing = [k for k in ("model", "prompt", "max_tokens") if k not in body]
    if missing:
        raise ProtocolError(400, "missing required field", "missing_field")
    extra = sorted(set(body) - SUPPORTED_FIELDS)
    if extra:
        raise ProtocolError(422, "unsupported parameter", "unsupported_parameter")
    model = body["model"]
    if not isinstance(model, str):
        raise ProtocolError(422, "model must be a string", "invalid_model")
    if model != model_name:
        raise ProtocolError(400, "unsupported model", "unknown_model")
    prompt = body["prompt"]
    if not isinstance(prompt, str) or not prompt:
        raise ProtocolError(422, "prompt must be a non-empty string", "invalid_prompt")
    max_tokens = body["max_tokens"]
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ProtocolError(422, "max_tokens must be a positive integer", "invalid_max_tokens")
    temperature = body.get("temperature", 0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ProtocolError(422, "temperature must be 0", "unsupported_temperature")
    if float(temperature) != 0.0:
        raise ProtocolError(422, "only temperature=0 is supported", "unsupported_temperature")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise ProtocolError(422, "stream must be a boolean", "invalid_stream")
    prompt_tokens = int(tokenizer.count_tokens(prompt))
    if prompt_tokens <= 0:
        raise ProtocolError(400, "prompt produced no tokens", "invalid_prompt")
    if prompt_tokens + max_tokens > int(max_context):
        raise ProtocolError(413, "request exceeds model context", "context_too_large")
    return CompletionRequest(
        id="",
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        stream=stream,
    )


class ByteTokenizer:
    """Deterministic fake tokenizer used by CPU serving tests; tokenizer is injectable."""

    def count_tokens(self, prompt: str) -> int:
        return len(prompt.encode("utf-8"))

    def token_to_bytes(self, token_id: int) -> bytes:
        return bytes([97 + (int(token_id) % 26)])

    def decode_ids(self, ids) -> str:
        return "".join(self.token_to_bytes(t).decode("utf-8") for t in ids)
