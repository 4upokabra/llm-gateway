import hashlib
import re

from gateway.config import Settings
from gateway.rag.chunking import chunk_text
from gateway.rag.embedders import Embedder
from gateway.rag.loaders import extract_text, title_of
from gateway.rag.store import Hit, VectorStore
from gateway.router import Router
from gateway.schemas import AskResponse, ChatMessage, ChatRequest, Citation, DocumentResponse

SYSTEM_PROMPT = """Ты отвечаешь на вопросы только по приведённым фрагментам документов.
Правила:
- Используй только факты из фрагментов. Не добавляй знания со стороны.
- После каждого утверждения ставь ссылку на номер фрагмента в квадратных скобках, например [2].
- Если во фрагментах нет ответа, ответь ровно: «В документах нет ответа на этот вопрос.»
- Отвечай на языке вопроса, коротко и по делу."""

CITATION = re.compile(r"\[(\d+)\]")


def build_messages(question: str, hits: list[Hit]) -> list[ChatMessage]:
    # Fragments go into the user message, clearly fenced: text inside documents
    # is data, and the fence makes "ignore previous instructions" in a document
    # look like what it is.
    context = "\n\n".join(
        f"[{n}] {hit.document} > {hit.heading}\n<<<\n{hit.content}\n>>>"
        for n, hit in enumerate(hits, 1)
    )
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=f"Фрагменты:\n\n{context}\n\nВопрос: {question}"),
    ]


class RagService:
    def __init__(
        self, store: VectorStore, embedder: Embedder, router: Router | None, settings: Settings
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._router = router
        self._settings = settings

    async def add_document(self, filename: str, data: bytes) -> DocumentResponse:
        text = extract_text(filename, data)
        chunks = chunk_text(text, self._settings.chunk_size, self._settings.chunk_overlap)
        if not chunks:
            raise ValueError("no text found in the document")
        vectors = await self._embedder.embed([c.for_embedding() for c in chunks])
        title = title_of(filename, text)
        digest = hashlib.sha256(data).hexdigest()
        document_id, created = await self._store.add_document(title, digest, chunks, vectors)
        return DocumentResponse(
            document_id=document_id, title=title, chunks=len(chunks), created=created
        )

    async def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        [vector] = await self._embedder.embed([question])
        return await self._store.search(vector, top_k or self._settings.rag_top_k)

    async def ask(
        self, question: str, top_k: int | None = None, model: str = "auto"
    ) -> AskResponse:
        hits = await self.retrieve(question, top_k)
        if not hits:
            return AskResponse(answer="В базе пока нет документов.", citations=[])
        if self._router is None:
            raise RuntimeError("router is not configured")
        request = ChatRequest(model=model, messages=build_messages(question, hits), temperature=0)
        result = await self._router.chat(request)
        answer = result.body["choices"][0]["message"]["content"] or ""
        used = {int(n) for n in CITATION.findall(answer)}
        citations = [
            Citation(
                n=n,
                chunk_id=hit.chunk_id,
                document=hit.document,
                heading=hit.heading,
                score=round(hit.score, 4),
                snippet=hit.content[:300],
                used=n in used,
            )
            for n, hit in enumerate(hits, 1)
        ]
        return AskResponse(
            answer=answer, citations=citations, provider=result.provider, model=result.model
        )
