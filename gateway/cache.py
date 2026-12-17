"""Response cache keyed by a hash of everything that affects the answer.

Only deterministic requests are cached (temperature 0), or when the client
asks for it with `X-Cache: force`: with temperature > 0 the user expects a
new answer each time.
"""

import hashlib
from typing import Any

import orjson
from redis.asyncio import Redis

from gateway.schemas import ChatRequest


def is_cacheable(request: ChatRequest, header: str | None) -> bool:
    if request.stream or header == "bypass":
        return False
    return header == "force" or request.temperature == 0


def cache_key(tier: str, request: ChatRequest) -> str:
    material = orjson.dumps(
        {"tier": tier, **request.upstream_payload()}, option=orjson.OPT_SORT_KEYS
    )
    return "cache:v1:" + hashlib.sha256(material).hexdigest()


class ResponseCache:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def get(self, key: str) -> dict[str, Any] | None:
        raw = await self._redis.get(key)
        if raw is None:
            return None
        value: dict[str, Any] = orjson.loads(raw)
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        await self._redis.set(key, orjson.dumps(value), ex=self._ttl)
