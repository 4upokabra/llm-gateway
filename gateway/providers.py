"""Client for any OpenAI-compatible API (OpenAI, DeepSeek, Gemini's OpenAI
endpoint, vLLM, the mock in this repo)."""

from collections.abc import AsyncGenerator
from typing import Any

import httpx
import orjson

from gateway.config import ProviderConfig


class ProviderError(Exception):
    def __init__(self, provider: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status


class ProviderUnavailable(ProviderError):
    """Worth trying the next provider: timeout, connection error, 5xx, 429."""


class ProviderRejected(ProviderError):
    """The request itself is bad (4xx): another provider will not fix it."""


class Provider:
    def __init__(
        self, name: str, config: ProviderConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.name = name
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers=headers,
            timeout=httpx.Timeout(config.timeout, connect=config.connect_timeout),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            transport=transport,
        )

    def _check(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        detail = response.text[:300]
        if status in (408, 429) or status >= 500:
            raise ProviderUnavailable(self.name, f"HTTP {status}: {detail}", status)
        raise ProviderRejected(self.name, f"HTTP {status}: {detail}", status)

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = {**payload, "model": model, "stream": False}
        try:
            response = await self._client.post("/chat/completions", json=body)
        except httpx.TransportError as exc:  # timeouts are TransportError too
            raise ProviderUnavailable(self.name, type(exc).__name__) from exc
        self._check(response)
        data: dict[str, Any] = response.json()
        return data

    async def stream_chat(
        self, model: str, payload: dict[str, Any]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yields parsed SSE chunks. Errors before the first chunk are
        ProviderUnavailable/ProviderRejected, so the router can fall back."""
        body = {
            **payload,
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            async with self._client.stream("POST", "/chat/completions", json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._check(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    yield orjson.loads(data)
        except httpx.TransportError as exc:
            raise ProviderUnavailable(self.name, type(exc).__name__) from exc

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        try:
            response = await self._client.post("/embeddings", json={"model": model, "input": texts})
        except httpx.TransportError as exc:
            raise ProviderUnavailable(self.name, type(exc).__name__) from exc
        self._check(response)
        items = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]

    async def aclose(self) -> None:
        await self._client.aclose()
