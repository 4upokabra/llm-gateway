"""Postgres + pgvector (CI service or docker compose).

DATABASE_URL=postgresql://gateway:gateway@localhost:5432/gateway pytest -m integration
"""

import os
import uuid
from collections.abc import AsyncIterator

import asyncpg
import pytest

from gateway.db import PostgresKeyStore, PostgresUsage, create_pool, migrate
from gateway.rag.chunking import Chunk
from gateway.rag.embedders import hash_embed
from gateway.rag.store import PgVectorStore

DSN = os.getenv("DATABASE_URL", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DSN, reason="DATABASE_URL is not set"),
]


@pytest.fixture
async def pool() -> AsyncIterator[asyncpg.Pool]:
    await migrate(DSN, 384)
    pool = await create_pool(DSN)
    await pool.execute("TRUNCATE documents, chunks, usage_log, api_keys RESTART IDENTITY CASCADE")
    yield pool
    await pool.close()


async def test_vector_search_returns_closest_chunk(pool: asyncpg.Pool) -> None:
    store = PgVectorStore(pool)
    texts = ["Отпуск 28 календарных дней", "Пароль меняется раз в 90 дней", "Офис открыт с 9 до 18"]
    chunks = [Chunk(i, "Политики", t) for i, t in enumerate(texts)]

    doc_id, created = await store.add_document(
        "HR", "hash-1", chunks, [hash_embed(t) for t in texts]
    )
    again, created_again = await store.add_document(
        "HR", "hash-1", chunks, [hash_embed(t) for t in texts]
    )
    hits = await store.search(hash_embed("сколько дней отпуск"), top_k=2)

    assert created
    assert not created_again
    assert again == doc_id
    assert hits[0].content == texts[0]
    assert hits[0].score > hits[1].score


async def test_keys_are_stored_hashed(pool: asyncpg.Pool) -> None:
    keys = PostgresKeyStore(pool)
    raw = f"sk-{uuid.uuid4().hex}"
    await keys.ensure(raw, "ci", rpm=10, daily_tokens=100)

    key = await keys.get(raw)
    stored = await pool.fetchval("SELECT key_hash FROM api_keys")

    assert key is not None
    assert key.rpm_limit == 10
    assert raw not in stored
    assert await keys.get("sk-wrong") is None


async def test_usage_summary(pool: asyncpg.Pool) -> None:
    keys = PostgresKeyStore(pool)
    await keys.ensure("sk-usage", "ci", 10, 100)
    key = await keys.get("sk-usage")
    assert key is not None
    usage = PostgresUsage(pool)
    row = {
        "api_key_id": key.id, "tier": "cheap", "provider": "p", "model": "m",
        "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.001,
        "cached": False, "latency_ms": 12, "fallbacks": 0,
    }  # fmt: skip
    await usage.record(row)
    await usage.record({**row, "cached": True, "prompt_tokens": 0, "completion_tokens": 0})

    [day] = await usage.summary(key.id, 1)

    assert day["requests"] == 2
    assert day["prompt_tokens"] == 10
    assert day["cached"] == 1
