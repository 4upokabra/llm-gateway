import httpx
import orjson
import pytest

from gateway.db import ApiKey
from gateway.main import Services
from tests.conftest import FaultyTransport, MemoryKeys, MemoryUsage, settle


def chat(text: str = "hi", **extra: object) -> dict[str, object]:
    return {"model": "cheap", "messages": [{"role": "user", "content": text}], **extra}


async def test_requires_api_key(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json=chat(), headers={"Authorization": ""})
    assert response.status_code == 401
    response = await client.post(
        "/v1/chat/completions", json=chat(), headers={"Authorization": "Bearer nope"}
    )
    assert response.status_code == 401


async def test_chat_completion_in_openai_format(
    client: httpx.AsyncClient, services: Services
) -> None:
    response = await client.post("/v1/chat/completions", json=chat("Привет"))

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert "Привет" in body["choices"][0]["message"]["content"]
    assert response.headers["X-Gateway-Provider"] == "mock-fast"
    assert response.headers["X-Cache"] == "BYPASS"

    await settle()
    usage = services.usage
    assert isinstance(usage, MemoryUsage)
    assert usage.rows[0]["prompt_tokens"] > 0


async def test_identical_deterministic_request_is_served_from_cache(
    client: httpx.AsyncClient, transports: dict[str, FaultyTransport]
) -> None:
    first = await client.post("/v1/chat/completions", json=chat("кэш?", temperature=0))
    second = await client.post("/v1/chat/completions", json=chat("кэш?", temperature=0))

    assert first.headers["X-Cache"] == "MISS"
    assert second.headers["X-Cache"] == "HIT"
    assert second.json() == first.json()
    assert transports["mock-fast"].calls == 1


async def test_non_deterministic_request_is_not_cached(
    client: httpx.AsyncClient, transports: dict[str, FaultyTransport]
) -> None:
    for _ in range(2):
        await client.post("/v1/chat/completions", json=chat("x", temperature=0.7))
    assert transports["mock-fast"].calls == 2


async def test_fallback_is_visible_in_headers(
    client: httpx.AsyncClient, transports: dict[str, FaultyTransport]
) -> None:
    transports["mock-fast"].mode = "connect"
    response = await client.post("/v1/chat/completions", json=chat())
    assert response.status_code == 200
    assert response.headers["X-Gateway-Provider"] == "mock-smart"
    assert response.headers["X-Gateway-Fallbacks"] == "1"


async def test_all_providers_down_is_503(
    client: httpx.AsyncClient, transports: dict[str, FaultyTransport]
) -> None:
    for t in transports.values():
        t.mode = "http503"
    response = await client.post("/v1/chat/completions", json=chat())
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "upstream_unavailable"


async def test_unknown_model(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/chat/completions", json={**chat(), "model": "gpt-17"})
    assert response.status_code == 400


async def test_rate_limit_per_key(client: httpx.AsyncClient, services: Services) -> None:
    services.keys = MemoryKeys(ApiKey(7, "tight", rpm_limit=2, daily_token_limit=10**6))
    codes = [(await client.post("/v1/chat/completions", json=chat())).status_code for _ in range(3)]
    assert codes[:2] == [200, 200]
    assert codes[2] == 429


async def test_daily_token_quota(client: httpx.AsyncClient, services: Services) -> None:
    services.keys = MemoryKeys(ApiKey(8, "small", rpm_limit=100, daily_token_limit=5))
    first = await client.post("/v1/chat/completions", json=chat("a fairly long prompt " * 5))
    second = await client.post("/v1/chat/completions", json=chat())
    assert first.status_code == 200
    assert second.status_code == 429
    assert "daily_tokens" in second.json()["error"]["message"]


async def test_streaming_sse(client: httpx.AsyncClient) -> None:
    async with client.stream("POST", "/v1/chat/completions", json=chat("поток", stream=True)) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [line async for line in r.aiter_lines() if line.startswith("data: ")]

    assert lines[-1] == "data: [DONE]"
    chunks = [orjson.loads(line[6:]) for line in lines[:-1]]
    text = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices")
    )
    assert "поток" in text


async def test_models_list(client: httpx.AsyncClient) -> None:
    ids = [m["id"] for m in (await client.get("/v1/models")).json()["data"]]
    assert ids == ["auto", "cheap", "strong"]


@pytest.mark.parametrize("path", ["/healthz", "/readyz"])
async def test_health(client: httpx.AsyncClient, path: str) -> None:
    assert (await client.get(path)).status_code == 200


async def test_rag_upload_and_ask_with_citations(client: httpx.AsyncClient) -> None:
    doc = (
        "# Политика отпусков\n\n## Длительность\n\n"
        "Ежегодный отпуск составляет 28 календарных дней. Его можно делить на части.\n\n"
        "## Больничный\n\nБольничный оформляется через электронный листок нетрудоспособности.\n"
    )
    files = {"file": ("vacation.md", doc.encode(), "text/markdown")}
    uploaded = await client.post("/v1/documents", files=files)
    again = await client.post("/v1/documents", files=files)

    assert uploaded.status_code == 201
    assert uploaded.json()["chunks"] == 2
    assert again.json()["created"] is False  # same content is stored once

    response = await client.post("/v1/ask", json={"question": "Сколько дней ежегодного отпуска?"})

    assert response.status_code == 200
    body = response.json()
    assert "28 календарных дней" in body["answer"]
    top = body["citations"][0]
    assert top["heading"] == "Политика отпусков > Длительность"
    assert top["used"] is True


async def test_upload_rejects_unknown_format(client: httpx.AsyncClient) -> None:
    files = {"file": ("image.png", b"\x89PNG", "image/png")}
    assert (await client.post("/v1/documents", files=files)).status_code == 422
