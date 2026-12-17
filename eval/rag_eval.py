"""RAG evaluation on eval/corpus + eval/questions.jsonl (20 questions).

Retrieval (offline, no API keys): the corpus is chunked exactly like the
gateway does it, embedded, and for each question we check where the expected
section lands in the top-k:

    hit@1  the right section is the first result
    hit@3  it is among the first three (what goes into the prompt)
    MRR    mean of 1/rank: rewards "almost first" more than "somewhere"

    python eval/rag_eval.py --embedder hashing     # lexical baseline, no model
    python eval/rag_eval.py --embedder fastembed   # multilingual MiniLM, pip install .[eval]

Answers (needs a running gateway with a real LLM): asks /v1/ask and checks
that the answer contains the expected facts and cites a source.

    python eval/rag_eval.py --gateway http://localhost:8000 --key dev-key-change-me
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from gateway.config import Settings  # noqa: E402
from gateway.rag.embedders import Embedder, HashingEmbedder  # noqa: E402
from gateway.rag.service import RagService  # noqa: E402
from gateway.rag.store import InMemoryVectorStore  # noqa: E402

FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class FastEmbedEmbedder:
    dim = 384

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(FASTEMBED_MODEL, cache_dir=str(ROOT / ".cache"))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]


def load_questions() -> list[dict[str, Any]]:
    lines = (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


async def evaluate_retrieval(embedder: Embedder, k: int) -> dict[str, Any]:
    rag = RagService(InMemoryVectorStore(), embedder, None, Settings())
    for path in sorted((ROOT / "corpus").glob("*.md")):
        await rag.add_document(path.name, path.read_bytes())

    rows = []
    for item in load_questions():
        hits = await rag.retrieve(item["q"], top_k=k)
        rank = next((i for i, h in enumerate(hits, 1) if h.heading.endswith(item["section"])), None)
        rows.append({"q": item["q"], "expected": item["section"], "rank": rank,
                     "top1": hits[0].heading if hits else None})  # fmt: skip
    n = len(rows)
    return {
        "questions": n,
        "hit@1": sum(r["rank"] == 1 for r in rows) / n,
        "hit@3": sum(r["rank"] is not None and r["rank"] <= 3 for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "misses": [r for r in rows if r["rank"] != 1],
    }


async def evaluate_answers(gateway: str, key: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(base_url=gateway, headers=headers, timeout=120) as client:
        for path in sorted((ROOT / "corpus").glob("*.md")):
            files = {"file": (path.name, path.read_bytes(), "text/markdown")}
            (await client.post("/v1/documents", files=files)).raise_for_status()
        rows = []
        for item in load_questions():
            response = await client.post("/v1/ask", json={"question": item["q"]})
            response.raise_for_status()
            body = response.json()
            answer = body["answer"].lower()
            rows.append({
                "q": item["q"],
                "facts_found": all(f.lower() in answer for f in item["facts"]),
                "cited": any(c["used"] for c in body["citations"]),
                "answer": body["answer"],
            })  # fmt: skip
    n = len(rows)
    return {
        "questions": n,
        "facts_found": sum(r["facts_found"] for r in rows) / n,
        "cited": sum(r["cited"] for r in rows) / n,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", choices=["hashing", "fastembed"], default="hashing")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--gateway")
    parser.add_argument("--key", default="dev-key-change-me")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.gateway:
        result = asyncio.run(evaluate_answers(args.gateway, args.key))
    else:
        embedder: Embedder = (
            HashingEmbedder() if args.embedder == "hashing" else FastEmbedEmbedder()
        )
        result = asyncio.run(evaluate_retrieval(embedder, args.k))
        result["embedder"] = args.embedder
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
