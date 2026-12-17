"""Mock OpenAI-compatible provider for local runs, CI and benchmarks.

It answers like an LLM would on the wire (JSON or SSE, usage, latency), so the
gateway can be tested without API keys. Faults are switched at runtime:

    curl -X POST localhost:9001/admin/mode -d '{"mode": "slow"}'   # hangs, the gateway times out
    curl -X POST localhost:9001/admin/mode -d '{"mode": "down"}'   # 503
    curl -X POST localhost:9001/admin/mode -d '{"mode": "ok", "latency_ms": 300}'

Run: uvicorn mockllm.app:app --port 9001
"""

import asyncio
import os
import random
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

import orjson
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from gateway.rag.embedders import hash_embed
from gateway.router import estimate_tokens

app = FastAPI(title="mock-llm")


class Mode(BaseModel):
    mode: Literal["ok", "down", "slow"] = "ok"
    latency_ms: int = int(os.getenv("MOCK_LATENCY_MS", "300"))
    token_delay_ms: int = int(os.getenv("MOCK_TOKEN_DELAY_MS", "15"))


STATE = Mode.model_validate({"mode": os.getenv("MOCK_MODE", "ok")})
NAME = os.getenv("MOCK_NAME", "mock")
FRAGMENT = re.compile(r"\[1\][^\n]*\n<<<\n(.*?)\n>>>", re.DOTALL)


def answer_for(messages: list[dict[str, Any]]) -> str:
    last = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")
    if not isinstance(last, str):
        last = " ".join(p.get("text", "") for p in last)
    fragment = FRAGMENT.search(last)
    if fragment:  # a RAG prompt: "answer" with the first sentence of fragment [1]
        first_sentence = re.split(r"(?<=[.!?])\s", fragment.group(1).strip(), maxsplit=1)[0]
        return f"{first_sentence} [1]"
    return f"[{NAME}] Ответ на: {last[:120]}"


async def fault() -> Response | None:
    if STATE.mode == "down":
        return JSONResponse({"error": {"message": "service unavailable"}}, status_code=503)
    if STATE.mode == "slow":
        await asyncio.sleep(120)
    return None


@app.post("/admin/mode")
async def set_mode(mode: Mode) -> Mode:
    global STATE
    STATE = mode
    return STATE


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "mode": STATE.mode}


@app.post("/v1/chat/completions", response_model=None)
async def chat(request: Request) -> Response:
    if (failed := await fault()) is not None:
        return failed
    body = await request.json()
    model = body.get("model", "mock")
    messages = body["messages"]
    text = answer_for(messages)
    prompt_tokens = estimate_tokens(" ".join(str(m.get("content")) for m in messages))
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": estimate_tokens(text),
        "total_tokens": prompt_tokens + estimate_tokens(text),
    }
    await asyncio.sleep(STATE.latency_ms / 1000 * random.uniform(0.8, 1.2))
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if body.get("stream"):
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamingResponse(
            stream(completion_id, model, text, usage if include_usage else None),
            media_type="text/event-stream",
        )
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
    )


async def stream(
    completion_id: str, model: str, text: str, usage: dict[str, int] | None
) -> AsyncIterator[bytes]:
    def event(choices: list[dict[str, Any]], **extra: Any) -> bytes:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": choices,
            **extra,
        }
        return b"data: " + orjson.dumps(chunk) + b"\n\n"

    yield event([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
    for word in re.findall(r"\S+\s*", text):
        await asyncio.sleep(STATE.token_delay_ms / 1000)
        yield event([{"index": 0, "delta": {"content": word}, "finish_reason": None}])
    yield event([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    if usage:
        yield event([], usage=usage)
    yield b"data: [DONE]\n\n"


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> Response:
    if (failed := await fault()) is not None:
        return failed
    body = await request.json()
    inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
    dim = int(os.getenv("MOCK_EMBEDDING_DIM", "384"))
    return JSONResponse(
        {
            "object": "list",
            "model": body.get("model", "mock-embed"),
            "data": [
                {"object": "embedding", "index": i, "embedding": hash_embed(text, dim)}
                for i, text in enumerate(inputs)
            ],
            "usage": {"prompt_tokens": sum(estimate_tokens(t) for t in inputs), "total_tokens": 0},
        }
    )
