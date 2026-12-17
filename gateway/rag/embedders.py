"""Embedders: something that turns texts into vectors of a fixed size."""

import math
import re
import zlib
from typing import Protocol

from gateway.providers import Provider

WORD = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def hash_embed(text: str, dim: int = 384) -> list[float]:
    """Feature hashing of words, no model needed.

    Words are cut to 6 letters as a crude stemmer, so "документ", "документы"
    and "документами" land in one bucket: enough for Russian morphology in a
    lexical baseline. crc32 is stable across processes (unlike hash()).
    """
    vector = [0.0] * dim
    for word in WORD.findall(text.lower()):
        if len(word) < 2:
            continue
        stem = word[:6]
        h = zlib.crc32(stem.encode())
        vector[h % dim] += 1.0 if (h >> 16) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class HashingEmbedder:
    """Lexical baseline; also what the mock provider returns."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t, self.dim) for t in texts]


class ProviderEmbedder:
    """/v1/embeddings of an OpenAI-compatible provider, in batches."""

    def __init__(self, provider: Provider, model: str, dim: int, batch_size: int = 64) -> None:
        self._provider = provider
        self._model = model
        self.dim = dim
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors += await self._provider.embed(self._model, batch)
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"embedding size {len(v)} != configured dim {self.dim}")
        return vectors
