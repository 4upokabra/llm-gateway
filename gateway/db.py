"""Postgres: API keys, usage log and the RAG vector store (pgvector)."""

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from importlib import resources
from typing import Any, Protocol

import asyncpg
from pgvector.asyncpg import register_vector

log = logging.getLogger("db")
MIGRATION_LOCK = 7_402_118


def hash_key(raw_key: str) -> str:
    # Keys are stored hashed: a leaked database does not leak working keys.
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def migrate(dsn: str, embedding_dim: int, attempts: int = 30) -> None:
    for attempt in range(1, attempts + 1):
        try:
            conn = await asyncpg.connect(dsn)
            break
        except (OSError, asyncpg.CannotConnectNowError):
            if attempt == attempts:
                raise
            log.info("waiting for Postgres (%d/%d)", attempt, attempts)
            await asyncio.sleep(1)
    try:
        # Every gunicorn worker runs this on start: the lock makes them take turns,
        # otherwise two concurrent CREATE EXTENSION calls collide.
        await conn.execute("SELECT pg_advisory_lock($1)", MIGRATION_LOCK)
        for file in sorted(resources.files("gateway.sql").iterdir(), key=lambda f: f.name):
            if file.name.endswith(".sql"):
                sql = file.read_text(encoding="utf-8").replace("{dim}", str(embedding_dim))
                await conn.execute(sql)
    finally:
        await conn.close()  # closing the session releases the advisory lock


async def create_pool(dsn: str) -> asyncpg.Pool:
    return await asyncpg.create_pool(dsn, min_size=2, max_size=20, init=register_vector)


@dataclass(frozen=True)
class ApiKey:
    id: int
    name: str
    rpm_limit: int
    daily_token_limit: int


class KeyStore(Protocol):
    async def get(self, raw_key: str) -> ApiKey | None: ...


class PostgresKeyStore:
    """Key lookup with a small in-process cache: one query per key per minute,
    not one per request. A revoked key keeps working for up to `ttl` seconds."""

    def __init__(self, pool: asyncpg.Pool, ttl: float = 60.0) -> None:
        self._pool = pool
        self._ttl = ttl
        self._cache: dict[str, tuple[float, ApiKey | None]] = {}

    async def get(self, raw_key: str) -> ApiKey | None:
        digest = hash_key(raw_key)
        now = time.monotonic()
        hit = self._cache.get(digest)
        if hit and now - hit[0] < self._ttl:
            return hit[1]
        row = await self._pool.fetchrow(
            "SELECT id, name, rpm_limit, daily_token_limit FROM api_keys "
            "WHERE key_hash = $1 AND revoked_at IS NULL",
            digest,
        )
        key = ApiKey(**dict(row)) if row else None
        self._cache[digest] = (now, key)
        return key

    async def ensure(self, raw_key: str, name: str, rpm: int, daily_tokens: int) -> None:
        await self._pool.execute(
            "INSERT INTO api_keys (name, key_hash, rpm_limit, daily_token_limit) "
            "VALUES ($1, $2, $3, $4) ON CONFLICT (key_hash) DO NOTHING",
            name,
            hash_key(raw_key),
            rpm,
            daily_tokens,
        )


class UsageSink(Protocol):
    async def record(self, row: dict[str, Any]) -> None: ...

    async def summary(self, key_id: int, days: int) -> list[dict[str, Any]]: ...


class PostgresUsage:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def record(self, row: dict[str, Any]) -> None:
        await self._pool.execute(
            "INSERT INTO usage_log (api_key_id, tier, provider, model, prompt_tokens, "
            "completion_tokens, cost_usd, cached, latency_ms, fallbacks) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
            row["api_key_id"],
            row["tier"],
            row["provider"],
            row["model"],
            row["prompt_tokens"],
            row["completion_tokens"],
            row["cost_usd"],
            row["cached"],
            row["latency_ms"],
            row["fallbacks"],
        )

    async def summary(self, key_id: int, days: int) -> list[dict[str, Any]]:
        rows = await self._pool.fetch(
            """
            SELECT date_trunc('day', created_at)::date AS day, provider, model,
                   count(*) AS requests,
                   sum(prompt_tokens) AS prompt_tokens,
                   sum(completion_tokens) AS completion_tokens,
                   round(sum(cost_usd), 6)::float AS cost_usd,
                   count(*) FILTER (WHERE cached) AS cached
            FROM usage_log
            WHERE api_key_id = $1 AND created_at >= now() - make_interval(days => $2)
            GROUP BY 1, 2, 3
            ORDER BY 1 DESC, 2, 3
            """,
            key_id,
            days,
        )
        return [{**dict(r), "day": r["day"].isoformat()} for r in rows]
