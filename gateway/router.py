"""Choose a provider chain for a request and walk it until one answers."""

import asyncio
import math
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from gateway.breaker import BreakerState, CircuitBreaker
from gateway.config import GatewayConfig, Settings, Target
from gateway.metrics import BREAKER_STATE, COST, FALLBACKS, PROVIDER_SECONDS, TOKENS
from gateway.providers import Provider, ProviderRejected, ProviderUnavailable
from gateway.schemas import ChatRequest, Usage


class UnknownModel(Exception):
    pass


class NoProviderAvailable(Exception):
    def __init__(self, attempts: list["Attempt"]) -> None:
        super().__init__("all providers failed: " + "; ".join(a.describe() for a in attempts))
        self.attempts = attempts


@dataclass
class Attempt:
    provider: str
    model: str
    error: str | None = None
    seconds: float = 0.0

    def describe(self) -> str:
        return f"{self.provider}/{self.model}: {self.error or 'ok'}"


@dataclass
class ChatResult:
    tier: str
    provider: str
    model: str
    body: dict[str, Any]
    usage: Usage
    cost: float = 0.0
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fallbacks(self) -> int:
        return len(self.attempts) - 1


@dataclass
class StreamResult:
    tier: str
    provider: str
    model: str
    target: Target
    chunks: AsyncIterator[dict[str, Any]]
    attempts: list[Attempt] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """~4 chars per token for English, ~2.5 for Russian. Good enough for
    routing and limits; exact counts come from the provider's `usage`."""
    if not text:
        return 0
    cyrillic = sum(1 for ch in text if "а" <= ch.lower() <= "я")
    chars_per_token = 2.5 if cyrillic > len(text) / 3 else 4.0
    return math.ceil(len(text) / chars_per_token)


class Router:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        settings: Settings,
    ) -> None:
        self.config = config
        self.providers = providers
        self.settings = settings
        self.breakers = {
            name: CircuitBreaker(settings.breaker_failure_threshold, settings.breaker_open_seconds)
            for name in providers
        }

    # --- choosing ---

    def resolve_tier(self, request: ChatRequest) -> str:
        if request.model in self.config.models:
            return request.model
        if request.model != "auto":
            raise UnknownModel(request.model)
        rule = self.config.auto
        text = request.text()
        lowered = text.lower()
        if estimate_tokens(text) > rule.short_prompt_tokens:
            return rule.strong
        if any(keyword in lowered for keyword in rule.complex_keywords):
            return rule.strong
        return rule.cheap

    def chain(self, tier: str) -> list[Target]:
        return [t for t in self.config.models[tier] if t.provider in self.providers]

    # --- calling ---

    async def chat(self, request: ChatRequest) -> ChatResult:
        tier = self.resolve_tier(request)
        payload = request.upstream_payload()
        attempts: list[Attempt] = []
        for target in self.chain(tier):
            breaker = self.breakers[target.provider]
            if not breaker.allow():
                attempts.append(Attempt(target.provider, target.model, "circuit open"))
                FALLBACKS.labels(target.provider, "circuit_open").inc()
                continue
            attempt = Attempt(target.provider, target.model)
            attempts.append(attempt)
            started = time.perf_counter()
            try:
                body = await self.providers[target.provider].chat(target.model, payload)
            except ProviderUnavailable as exc:
                self._failed(target, breaker, attempt, started, exc)
                continue
            except ProviderRejected:
                breaker.record_success()  # the provider is alive, the request is bad
                self._observe(target, "rejected", started)
                raise
            breaker.record_success()
            self._update_breaker_gauge(target.provider)
            attempt.seconds = self._observe(target, "ok", started)
            usage = self._usage(body, request)
            cost = self.account(target, usage)
            return ChatResult(tier, target.provider, target.model, body, usage, cost, attempts)
        raise NoProviderAvailable(attempts)

    async def stream(self, request: ChatRequest) -> StreamResult:
        """Fallback is possible only until the first chunk reaches the client.
        After that the answer is half-sent and cannot switch providers."""
        tier = self.resolve_tier(request)
        payload = request.upstream_payload()
        attempts: list[Attempt] = []
        for target in self.chain(tier):
            breaker = self.breakers[target.provider]
            if not breaker.allow():
                attempts.append(Attempt(target.provider, target.model, "circuit open"))
                FALLBACKS.labels(target.provider, "circuit_open").inc()
                continue
            attempt = Attempt(target.provider, target.model)
            attempts.append(attempt)
            started = time.perf_counter()
            upstream = self.providers[target.provider].stream_chat(target.model, payload)
            try:
                async with asyncio.timeout(self.settings.first_token_timeout):
                    first = await anext(upstream)
            except (ProviderUnavailable, TimeoutError, StopAsyncIteration) as exc:
                await upstream.aclose()
                self._failed(target, breaker, attempt, started, exc)
                continue
            except ProviderRejected:
                breaker.record_success()
                raise
            breaker.record_success()
            self._update_breaker_gauge(target.provider)
            attempt.seconds = self._observe(target, "ok", started)
            chunks = _prepend(first, upstream)
            return StreamResult(tier, target.provider, target.model, target, chunks, attempts)
        raise NoProviderAvailable(attempts)

    # --- bookkeeping ---

    def _failed(
        self,
        target: Target,
        breaker: CircuitBreaker,
        attempt: Attempt,
        started: float,
        exc: BaseException,
    ) -> None:
        breaker.record_failure()
        self._update_breaker_gauge(target.provider)
        attempt.error = str(exc) or type(exc).__name__
        attempt.seconds = self._observe(target, "unavailable", started)
        reason = "timeout" if isinstance(exc, TimeoutError) or "Timeout" in str(exc) else "error"
        FALLBACKS.labels(target.provider, reason).inc()

    def _observe(self, target: Target, outcome: str, started: float) -> float:
        seconds = time.perf_counter() - started
        PROVIDER_SECONDS.labels(target.provider, target.model, outcome).observe(seconds)
        return seconds

    def _update_breaker_gauge(self, provider: str) -> None:
        state = self.breakers[provider].state
        BREAKER_STATE.labels(provider).set(0 if state is BreakerState.CLOSED else 1)

    def _usage(self, body: dict[str, Any], request: ChatRequest) -> Usage:
        if isinstance(body.get("usage"), dict):
            return Usage.model_validate(body["usage"])
        content = body.get("choices", [{}])[0].get("message", {}).get("content") or ""
        prompt, completion = estimate_tokens(request.text()), estimate_tokens(content)
        return Usage(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        )

    def account(self, target: Target, usage: Usage) -> float:
        """Token and cost metrics; returns the cost in USD."""
        price = self.config.price(target.model)
        cost = (usage.prompt_tokens * price.input + usage.completion_tokens * price.output) / 1e6
        TOKENS.labels(target.provider, target.model, "prompt").inc(usage.prompt_tokens)
        TOKENS.labels(target.provider, target.model, "completion").inc(usage.completion_tokens)
        COST.labels(target.provider, target.model).inc(cost)
        return cost


async def _prepend(
    first: dict[str, Any], rest: AsyncIterator[dict[str, Any]]
) -> AsyncIterator[dict[str, Any]]:
    yield first
    async for chunk in rest:
        yield chunk
