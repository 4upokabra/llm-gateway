import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any

import orjson
from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, ORJSONResponse, Response, StreamingResponse
from redis.asyncio import Redis

from gateway.cache import ResponseCache, cache_key, is_cacheable
from gateway.config import GatewayConfig, Settings, get_settings, load_config
from gateway.db import (
    ApiKey,
    KeyStore,
    PostgresKeyStore,
    PostgresUsage,
    UsageSink,
    create_pool,
    migrate,
)
from gateway.limits import Limiter
from gateway.metrics import CACHE, RATE_LIMITED, REQUEST_SECONDS, REQUESTS, metrics
from gateway.providers import Provider, ProviderError, ProviderRejected
from gateway.rag.embedders import ProviderEmbedder
from gateway.rag.loaders import UnsupportedFormat
from gateway.rag.service import RagService
from gateway.rag.store import PgVectorStore
from gateway.router import ChatResult, NoProviderAvailable, Router, UnknownModel, estimate_tokens
from gateway.schemas import AskRequest, AskResponse, ChatRequest, DocumentResponse, Usage

log = logging.getLogger("gateway")


@dataclass
class Services:
    settings: Settings
    config: GatewayConfig
    redis: Redis
    router: Router
    cache: ResponseCache
    limiter: Limiter
    keys: KeyStore
    usage: UsageSink
    rag: RagService | None
    _tasks: set[asyncio.Task[None]] = field(default_factory=set)

    def spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        """Fire-and-forget with a strong reference: asyncio keeps only weak
        references to tasks, so an unreferenced task can be garbage collected."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def record_usage(self, row: dict[str, Any]) -> None:
        try:
            await self.usage.record(row)
        except Exception:
            log.exception("failed to write usage")


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


Svc = Annotated[Services, Depends(get_services)]


def openai_error(status_code: int, message: str, kind: str, **headers: str) -> JSONResponse:
    """Errors in the OpenAI shape, so OpenAI SDKs show a readable message."""
    return JSONResponse(
        {"error": {"message": message, "type": kind}}, status_code=status_code, headers=headers
    )


async def require_key(request: Request, services: Svc) -> ApiKey:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    key = await services.keys.get(token)
    if key is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid API key")
    return key


Key = Annotated[ApiKey, Depends(require_key)]


def usage_row(
    key: ApiKey, tier: str, result: ChatResult | None, usage: Usage, cost: float, started: float
) -> dict[str, Any]:
    return {
        "api_key_id": key.id,
        "tier": tier,
        "provider": result.provider if result else None,
        "model": result.model if result else None,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cost_usd": cost,
        "cached": result is None,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "fallbacks": result.fallbacks if result else 0,
    }


def gateway_headers(
    tier: str, provider: str, model: str, fallbacks: int, cache: str
) -> dict[str, str]:
    return {
        "X-Gateway-Tier": tier,
        "X-Gateway-Provider": provider,
        "X-Gateway-Model": model,
        "X-Gateway-Fallbacks": str(fallbacks),
        "X-Cache": cache,
    }


async def chat_completions(body: ChatRequest, request: Request, key: Key, s: Svc) -> Response:
    started = time.perf_counter()
    decision = await s.limiter.check(key.id, key.rpm_limit, key.daily_token_limit)
    if not decision.allowed:
        RATE_LIMITED.labels(decision.reason).inc()
        return openai_error(
            429,
            f"limit exceeded: {decision.reason}",
            "rate_limit_error",
            **{"Retry-After": str(math.ceil(decision.retry_after))},
        )
    try:
        tier = s.router.resolve_tier(body)
    except UnknownModel:
        return openai_error(400, f"unknown model {body.model!r}", "invalid_request_error")

    if body.stream:
        return await stream_completion(body, tier, key, s, started)

    cacheable = is_cacheable(body, request.headers.get("x-cache"))
    ckey = cache_key(tier, body) if cacheable else ""
    if cacheable:
        cached = await s.cache.get(ckey)
        if cached is not None:
            CACHE.labels("hit").inc()
            REQUESTS.labels(tier, "ok").inc()
            REQUEST_SECONDS.labels("chat", "hit").observe(time.perf_counter() - started)
            s.spawn(s.record_usage(usage_row(key, tier, None, Usage(), 0.0, started)))
            headers = gateway_headers(tier, cached["provider"], cached["model"], 0, "HIT")
            return ORJSONResponse(cached["body"], headers=headers)
        CACHE.labels("miss").inc()

    try:
        result = await s.router.chat(body)
    except NoProviderAvailable as exc:
        REQUESTS.labels(tier, "unavailable").inc()
        return openai_error(503, str(exc), "upstream_unavailable")
    except ProviderRejected as exc:
        REQUESTS.labels(tier, "rejected").inc()
        return openai_error(exc.status or 400, str(exc), "upstream_rejected")

    if cacheable:
        await s.cache.set(
            ckey, {"body": result.body, "provider": result.provider, "model": result.model}
        )
    await s.limiter.add_tokens(key.id, result.usage.total_tokens)
    s.spawn(s.record_usage(usage_row(key, tier, result, result.usage, result.cost, started)))
    REQUESTS.labels(tier, "ok").inc()
    REQUEST_SECONDS.labels("chat", "miss" if cacheable else "bypass").observe(
        time.perf_counter() - started
    )
    headers = gateway_headers(
        tier, result.provider, result.model, result.fallbacks, "MISS" if cacheable else "BYPASS"
    )
    return ORJSONResponse(result.body, headers=headers)


async def stream_completion(
    body: ChatRequest, tier: str, key: ApiKey, s: Services, started: float
) -> Response:
    try:
        result = await s.router.stream(body)
    except NoProviderAvailable as exc:
        REQUESTS.labels(tier, "unavailable").inc()
        return openai_error(503, str(exc), "upstream_unavailable")
    except ProviderRejected as exc:
        REQUESTS.labels(tier, "rejected").inc()
        return openai_error(exc.status or 400, str(exc), "upstream_rejected")

    async def events() -> AsyncIterator[bytes]:
        parts: list[str] = []
        usage: Usage | None = None
        try:
            async for chunk in result.chunks:
                if chunk.get("usage"):
                    usage = Usage.model_validate(chunk["usage"])
                for choice in chunk.get("choices") or []:
                    parts.append((choice.get("delta") or {}).get("content") or "")
                yield b"data: " + orjson.dumps(chunk) + b"\n\n"
        except ProviderError as exc:
            # Half of the answer is already with the client: no fallback now.
            error = {"error": {"message": str(exc), "type": "upstream_error"}}
            yield b"data: " + orjson.dumps(error) + b"\n\n"
        finally:
            if usage is None:
                prompt, completion = estimate_tokens(body.text()), estimate_tokens("".join(parts))
                usage = Usage(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    total_tokens=prompt + completion,
                )
            cost = s.router.account(result.target, usage)
            s.spawn(s.limiter.add_tokens(key.id, usage.total_tokens))
            row = usage_row(key, tier, None, usage, cost, started)
            row.update(cached=False, provider=result.provider, model=result.model)
            s.spawn(s.record_usage(row))
            REQUESTS.labels(tier, "ok").inc()
            REQUEST_SECONDS.labels("chat_stream", "bypass").observe(time.perf_counter() - started)
        yield b"data: [DONE]\n\n"

    headers = gateway_headers(
        tier, result.provider, result.model, len(result.attempts) - 1, "BYPASS"
    )
    headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


async def list_models(s: Svc) -> dict[str, Any]:
    names = ["auto", *s.config.models]
    return {
        "object": "list",
        "data": [{"id": n, "object": "model", "owned_by": "gateway"} for n in names],
    }


def require_rag(s: Services) -> RagService:
    if s.rag is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "embeddings provider is disabled")
    return s.rag


async def upload_document(file: UploadFile, key: Key, s: Svc) -> DocumentResponse:
    rag = require_rag(s)
    data = await file.read(s.settings.max_upload_bytes + 1)
    if len(data) > s.settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file is too large")
    try:
        return await rag.add_document(file.filename or "document.md", data)
    except (UnsupportedFormat, ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


async def ask(body: AskRequest, key: Key, s: Svc) -> AskResponse:
    rag = require_rag(s)
    started = time.perf_counter()
    try:
        response = await rag.ask(body.question, body.top_k, body.model)
    except NoProviderAvailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except UnknownModel as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown model {exc}") from exc
    except ProviderError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    REQUEST_SECONDS.labels("ask", "bypass").observe(time.perf_counter() - started)
    return response


async def usage(key: Key, s: Svc, days: Annotated[int, Query(ge=1, le=90)] = 30) -> dict[str, Any]:
    return {
        "key": key.name,
        "tokens_today": await s.limiter.tokens_today(key.id),
        "daily_token_limit": key.daily_token_limit,
        "rpm_limit": key.rpm_limit,
        "by_day": await s.usage.summary(key.id, days),
    }


async def healthz() -> dict[str, str]:
    return {"status": "ok"}


async def readyz(s: Svc, response: Response) -> dict[str, Any]:
    try:
        await s.redis.ping()
    except Exception:  # any failure means "not ready"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "redis unavailable"}
    breakers = {name: b.state.value for name, b in s.router.breakers.items()}
    return {"status": "ready", "providers": breakers}


async def build_services(settings: Settings) -> tuple[Services, list[Any]]:
    """Real dependencies. Returns the services and things to close on shutdown."""
    config = load_config(settings.config_path)
    providers = {n: Provider(n, c) for n, c in config.providers.items() if c.enabled}
    log.info("enabled providers: %s", ", ".join(providers) or "none")
    router = Router(config, providers, settings)
    redis = Redis.from_url(settings.redis_url, max_connections=256)
    await migrate(settings.database_url, config.embeddings.dim)
    pool = await create_pool(settings.database_url)
    keys = PostgresKeyStore(pool)
    if settings.bootstrap_api_key:
        await keys.ensure(
            settings.bootstrap_api_key,
            "bootstrap",
            settings.default_rpm,
            settings.default_daily_tokens,
        )
    rag = None
    embed_provider = providers.get(config.embeddings.provider)
    if embed_provider is not None:
        embedder = ProviderEmbedder(embed_provider, config.embeddings.model, config.embeddings.dim)
        rag = RagService(PgVectorStore(pool), embedder, router, settings)
    services = Services(
        settings=settings,
        config=config,
        redis=redis,
        router=router,
        cache=ResponseCache(redis, settings.cache_ttl_seconds),
        limiter=Limiter(redis),
        keys=keys,
        usage=PostgresUsage(pool),
        rag=rag,
    )
    return services, [*providers.values(), redis, pool]


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        closables: list[Any] = []
        if services is None:
            app.state.services, closables = await build_services(settings)
        else:
            app.state.services = services
        yield
        for item in closables:
            await (item.aclose() if hasattr(item, "aclose") else item.close())

    app = FastAPI(title="llm-gateway", version="0.1.0", lifespan=lifespan)
    for path in ("/v1/chat/completions", "/v1/chat"):
        app.add_api_route(
            path, chat_completions, methods=["POST"], tags=["chat"], response_model=None
        )
    app.add_api_route("/v1/models", list_models, methods=["GET"], tags=["chat"])
    app.add_api_route(
        "/v1/documents", upload_document, methods=["POST"], status_code=201, tags=["rag"]
    )
    app.add_api_route("/v1/ask", ask, methods=["POST"], tags=["rag"])
    app.add_api_route("/v1/usage", usage, methods=["GET"], tags=["usage"])
    app.add_api_route("/healthz", healthz, methods=["GET"], tags=["ops"])
    app.add_api_route("/readyz", readyz, methods=["GET"], tags=["ops"])
    app.add_route("/metrics", metrics, include_in_schema=False)
    return app


app = create_app()
