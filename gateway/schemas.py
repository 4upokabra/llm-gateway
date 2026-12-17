from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    """Subset of the OpenAI Chat Completions request. Unknown fields are kept
    (extra="allow") and passed to the provider as is."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=32_000)

    def text(self) -> str:
        parts: list[str] = []
        for message in self.messages:
            if isinstance(message.content, str):
                parts.append(message.content)
            elif isinstance(message.content, list):
                parts += [p.get("text", "") for p in message.content if p.get("type") == "text"]
        return "\n".join(parts)

    def upstream_payload(self) -> dict[str, Any]:
        """Body for the provider: everything except our routing name."""
        return self.model_dump(exclude={"model"}, exclude_none=True)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    model: str = "auto"


class Citation(BaseModel):
    n: int
    chunk_id: int
    document: str
    heading: str
    score: float
    snippet: str
    used: bool


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    provider: str | None = None
    model: str | None = None


class DocumentResponse(BaseModel):
    document_id: int
    title: str
    chunks: int
    created: bool
