from dataclasses import dataclass, replace
from typing import Any, Protocol

import asyncpg
import numpy as np

from gateway.rag.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document: str
    heading: str
    content: str
    score: float  # cosine similarity, 1.0 = same direction


class VectorStore(Protocol):
    async def add_document(
        self, title: str, content_hash: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> tuple[int, bool]: ...

    async def search(self, vector: list[float], top_k: int) -> list[Hit]: ...


class PgVectorStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def add_document(
        self, title: str, content_hash: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> tuple[int, bool]:
        """Returns (document_id, created). The same content is stored once."""
        async with self._pool.acquire() as conn, conn.transaction():
            document_id = await conn.fetchval(
                "INSERT INTO documents (title, content_hash) VALUES ($1, $2) "
                "ON CONFLICT (content_hash) DO NOTHING RETURNING id",
                title,
                content_hash,
            )
            if document_id is None:
                existing = await conn.fetchval(
                    "SELECT id FROM documents WHERE content_hash = $1", content_hash
                )
                return int(existing), False
            await conn.executemany(
                "INSERT INTO chunks (document_id, ord, heading, content, embedding) "
                "VALUES ($1, $2, $3, $4, $5)",
                [
                    (document_id, c.ord, c.heading, c.content, np.asarray(v, dtype=np.float32))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
            return int(document_id), True

    async def search(self, vector: list[float], top_k: int) -> list[Hit]:
        # <=> is cosine distance; ORDER BY it uses the HNSW index.
        rows = await self._pool.fetch(
            """
            SELECT c.id, d.title, c.heading, c.content, 1 - (c.embedding <=> $1) AS score
            FROM chunks c JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> $1
            LIMIT $2
            """,
            np.asarray(vector, dtype=np.float32),
            top_k,
        )
        return [
            Hit(r["id"], r["title"], r["heading"], r["content"], float(r["score"])) for r in rows
        ]


class InMemoryVectorStore:
    """Exact search with numpy: for tests and the offline RAG evaluation."""

    def __init__(self) -> None:
        self._hits: list[Hit] = []
        self._vectors: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        self._hashes: dict[str, int] = {}

    async def add_document(
        self, title: str, content_hash: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> tuple[int, bool]:
        if content_hash in self._hashes:
            return self._hashes[content_hash], False
        document_id = len(self._hashes) + 1
        self._hashes[content_hash] = document_id
        for chunk, vector in zip(chunks, vectors, strict=True):
            v = np.asarray(vector, dtype=np.float32)
            self._vectors.append(v / (np.linalg.norm(v) or 1.0))
            self._hits.append(Hit(len(self._hits) + 1, title, chunk.heading, chunk.content, 0.0))
        return document_id, True

    async def search(self, vector: list[float], top_k: int) -> list[Hit]:
        if not self._vectors:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = np.stack(self._vectors) @ q
        best = np.argsort(-scores)[:top_k]
        return [replace(self._hits[i], score=float(scores[i])) for i in best]
