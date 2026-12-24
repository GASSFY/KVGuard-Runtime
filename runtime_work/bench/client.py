"""T19 local HTTP client helper and smoke CLI."""
from __future__ import annotations

import argparse
import asyncio
import json

import aiohttp


class LocalClient:
    def __init__(self, base_url: str, *, timeout: float = 10.0):
        if not base_url.startswith("http://127.0.0.1"):
            raise ValueError("LocalClient only talks to 127.0.0.1")
        self.base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)

    async def health(self) -> dict:
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(self.base_url + "/health") as resp:
                return {"status": resp.status, "json": await resp.json()}

    async def metrics(self) -> tuple[int, str]:
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(self.base_url + "/metrics") as resp:
                return resp.status, await resp.text()

    async def complete(self, prompt: str, *, model: str, max_tokens: int,
                       temperature: float = 0, stream: bool = False):
        payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                   "temperature": temperature, "stream": stream}
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.post(self.base_url + "/v1/completions", json=payload) as resp:
                request_id = resp.headers.get("X-Request-ID")
                if resp.status != 200:
                    return {"status": resp.status, "error": await resp.json(),
                            "request_id": request_id}
                if not stream:
                    return {"status": 200, "json": await resp.json(),
                            "request_id": request_id}
                events = []
                async for raw in resp.content:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    events.append(json.loads(data))
                return {"status": 200, "events": events, "request_id": request_id}

    async def cancel(self, request_id: str) -> dict:
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.delete(self.base_url + f"/requests/{request_id}") as resp:
                return {"status": resp.status, "json": await resp.json()}


async def _main(args):
    client = LocalClient(args.url)
    result = await client.complete(args.prompt, model=args.model, max_tokens=args.max_tokens,
                                   stream=args.stream)
    print(json.dumps(result, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--prompt", default="x" * 40)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)
    asyncio.run(_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
