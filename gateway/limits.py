"""Per-key limits in Redis: requests per minute (token bucket) and tokens per day."""

import time
from dataclasses import dataclass
from datetime import UTC, datetime

from redis.asyncio import Redis

# Token bucket: `capacity` requests, refilled at `rate` per second. Unlike a
# fixed window it has no double burst at the window edge, and it allows a short
# burst up to `capacity` after an idle period.
# KEYS[1] bucket; ARGV: capacity, rate per second, now in ms, cost
BUCKET_LUA = """
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1]) or capacity
local ts = tonumber(state[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) / 1000 * rate)
local retry_ms = 0
if tokens >= cost then
  tokens = tokens - cost
else
  retry_ms = math.ceil((cost - tokens) / rate * 1000)
end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now)
redis.call('PEXPIRE', KEYS[1], math.ceil(capacity / rate * 1000) + 1000)
return retry_ms
"""


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    retry_after: float = 0.0
    reason: str = ""


class Limiter:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis
        self._bucket = redis.register_script(BUCKET_LUA)

    @staticmethod
    def _day_key(key_id: int) -> str:
        return f"tokens:{key_id}:{datetime.now(UTC):%Y%m%d}"

    async def check(self, key_id: int, rpm: int, daily_tokens: int) -> LimitDecision:
        used = int(await self._redis.get(self._day_key(key_id)) or 0)
        if used >= daily_tokens:
            return LimitDecision(False, 3600.0, "daily_tokens")
        retry_ms = int(
            await self._bucket(
                keys=[f"rpm:{key_id}"], args=[rpm, rpm / 60, int(time.time() * 1000), 1]
            )
        )
        if retry_ms > 0:
            return LimitDecision(False, retry_ms / 1000, "rpm")
        return LimitDecision(True)

    async def add_tokens(self, key_id: int, tokens: int) -> None:
        key = self._day_key(key_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incrby(key, tokens)
            pipe.expire(key, 2 * 86400)
            await pipe.execute()

    async def tokens_today(self, key_id: int) -> int:
        return int(await self._redis.get(self._day_key(key_id)) or 0)
