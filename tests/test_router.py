import pytest

from gateway.providers import ProviderRejected
from gateway.router import NoProviderAvailable, Router, UnknownModel, estimate_tokens
from gateway.schemas import ChatMessage, ChatRequest
from tests.conftest import FaultyTransport


def ask(text: str, model: str = "auto", **kwargs: object) -> ChatRequest:
    return ChatRequest(model=model, messages=[ChatMessage(role="user", content=text)], **kwargs)


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("ж" * 250) == 100


@pytest.mark.parametrize(
    ("text", "tier"),
    [
        ("Привет! Как дела?", "cheap"),
        ("Напиши код на Python для сортировки", "strong"),  # keyword
        ("слово " * 400, "strong"),  # long prompt
    ],
)
def test_auto_routing(router: Router, text: str, tier: str) -> None:
    assert router.resolve_tier(ask(text)) == tier


def test_explicit_and_unknown_model(router: Router) -> None:
    assert router.resolve_tier(ask("hi", model="strong")) == "strong"
    with pytest.raises(UnknownModel):
        router.resolve_tier(ask("hi", model="gpt-17"))


async def test_happy_path(router: Router) -> None:
    result = await router.chat(ask("hi"))
    assert result.provider == "mock-fast"
    assert result.fallbacks == 0
    assert result.usage.total_tokens > 0
    assert result.cost > 0


@pytest.mark.parametrize("fault", ["http503", "connect", "timeout"])
async def test_falls_back_to_the_next_provider(
    router: Router, transports: dict[str, FaultyTransport], fault: str
) -> None:
    transports["mock-fast"].mode = fault

    result = await router.chat(ask("hi"))

    assert result.provider == "mock-smart"
    assert result.fallbacks == 1
    assert result.attempts[0].error


async def test_bad_request_is_not_retried_elsewhere(
    router: Router, transports: dict[str, FaultyTransport]
) -> None:
    transports["mock-fast"].mode = "http400"
    with pytest.raises(ProviderRejected):
        await router.chat(ask("hi"))
    assert transports["mock-smart"].calls == 0


async def test_all_down(router: Router, transports: dict[str, FaultyTransport]) -> None:
    for t in transports.values():
        t.mode = "http503"
    with pytest.raises(NoProviderAvailable) as error:
        await router.chat(ask("hi"))
    assert len(error.value.attempts) == 2


async def test_open_breaker_skips_provider_without_calling_it(
    router: Router, transports: dict[str, FaultyTransport]
) -> None:
    transports["mock-fast"].mode = "connect"
    for _ in range(3):  # threshold in the test settings
        await router.chat(ask("hi"))
    calls = transports["mock-fast"].calls

    result = await router.chat(ask("hi"))

    assert transports["mock-fast"].calls == calls  # not even tried
    assert result.attempts[0].error == "circuit open"
    assert result.provider == "mock-smart"


async def test_stream_falls_back_before_first_chunk(
    router: Router, transports: dict[str, FaultyTransport]
) -> None:
    transports["mock-fast"].mode = "http503"

    result = await router.stream(ask("hi", stream=True))
    chunks = [c async for c in result.chunks]

    assert result.provider == "mock-smart"
    text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
    assert "Ответ на: hi" in text
    assert any(c.get("usage") for c in chunks)
