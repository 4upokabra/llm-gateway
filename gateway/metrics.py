import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)
from starlette.requests import Request
from starlette.responses import Response

LLM_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)

REQUESTS = Counter(
    "gateway_requests_total", "Chat requests by public model and outcome", ["tier", "outcome"]
)
REQUEST_SECONDS = Histogram(
    "gateway_request_duration_seconds",
    "Whole request in the gateway, including cache and fallbacks",
    ["endpoint", "cache"],
    buckets=LLM_BUCKETS,
)
PROVIDER_SECONDS = Histogram(
    "gateway_provider_duration_seconds",
    "One upstream call",
    ["provider", "model", "outcome"],
    buckets=LLM_BUCKETS,
)
FALLBACKS = Counter(
    "gateway_fallbacks_total",
    "Upstream attempts that failed over to the next one",
    ["provider", "reason"],
)
BREAKER_STATE = Gauge(
    "gateway_breaker_open",
    "1 when the provider's circuit breaker is open or half-open",
    ["provider"],
    multiprocess_mode="max",
)
TOKENS = Counter("gateway_tokens_total", "Tokens", ["provider", "model", "kind"])
COST = Counter("gateway_cost_usd_total", "Estimated cost, USD", ["provider", "model"])
CACHE = Counter("gateway_cache_total", "Response cache lookups", ["result"])
RATE_LIMITED = Counter("gateway_rate_limited_total", "Rejected by limits", ["reason"])


def metrics(_: Request) -> Response:
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)  # type: ignore[no-untyped-call]
        data = generate_latest(registry)
    else:
        data = generate_latest()
    return Response(data, media_type=CONTENT_TYPE_LATEST)
