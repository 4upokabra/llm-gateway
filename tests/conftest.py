import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import fakeredis
import httpx
import pytest
from fastapi import FastAPI

import mockllm.app as mock
from gateway.cache import ResponseCache
from gateway.config import GatewayConfig, Settings, load_config
from gateway.db import ApiKey
from gateway.limits import Limiter
from gateway.main import Services, create_app
from gateway.providers import Provider
from gateway.rag.embedders import HashingEmbedder
from gateway.rag.service import RagService
from gateway.rag.store import InMemoryVectorStore
from gateway.router import Router

ROOT = Path(__file__).resolve().parents[1]
API_KEY = "test-key"


class FaultyTransport(httpx.AsyncBaseTransport):
    """Sends requests to the in-process mock LLM, or fails on demand."""

    def __init__(self) -> None:
        self.inner = httpx.ASGITransport(app=mock.app)
        self.mode = "ok"  # ok | http503 | http400 | connect | timeout
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        match self.mode:
            case "connect":
                raise httpx.ConnectError("connection refused", request=request)
            case "timeout":
                raise httpx.ReadTimeout("read timed out", request=request)
            case "http503":
                return httpx.Response(503, json={"error": "down"}, request=request)
            case "http400":
                return httpx.Response(400, json={"error": "context too long"}, request=request)
        return await self.inner.handle_async_request(request)


@pytest.fixture(autouse=True)
def fast_mock() -> None:
    mock.STATE = mock.Mode(mode="ok", latency_ms=0, token_delay_ms=0)


@pytest.fixture
def settings() -> Settings:
    return Settings(breaker_failure_threshold=3, breaker_open_seconds=30, first_token_timeout=1.0)


@pytest.fixture
def config() -> GatewayConfig:
    return load_config(ROOT / "providers.yaml")


@pytest.fixture
def transports(config: GatewayConfig) -> dict[str, FaultyTransport]:
    return {name: FaultyTransport() for name in config.providers}


@pytest.fixture
def router(
    config: GatewayConfig, settings: Settings, transports: dict[str, FaultyTransport]
) -> Router:
    providers = {
        name: Provider(name, cfg, transport=transports[name])
        for name, cfg in config.providers.items()
    }
    return Router(config, providers, settings)


class MemoryKeys:
    def __init__(self, key: ApiKey) -> None:
        self.key = key

    async def get(self, raw_key: str) -> ApiKey | None:
        return self.key if raw_key == API_KEY else None


class MemoryUsage:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def record(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    async def summary(self, key_id: int, days: int) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["api_key_id"] == key_id]


@pytest.fixture
async def services(
    settings: Settings, config: GatewayConfig, router: Router
) -> AsyncIterator[Services]:
    redis = fakeredis.FakeAsyncRedis()
    rag = RagService(
        InMemoryVectorStore(), HashingEmbedder(config.embeddings.dim), router, settings
    )
    yield Services(
        settings=settings,
        config=config,
        redis=redis,
        router=router,
        cache=ResponseCache(redis, 60),
        limiter=Limiter(redis),
        keys=MemoryKeys(ApiKey(1, "test", rpm_limit=1000, daily_token_limit=1_000_000)),
        usage=MemoryUsage(),
        rag=rag,
    )
    await redis.aclose()


@pytest.fixture
async def app(settings: Settings, services: Services) -> AsyncIterator[FastAPI]:
    app = create_app(settings, services)
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway",
        headers={"Authorization": f"Bearer {API_KEY}"},
    ) as client:
        yield client


async def settle() -> None:
    """Let fire-and-forget tasks (usage log) finish."""
    for _ in range(5):
        await asyncio.sleep(0)
