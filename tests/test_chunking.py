from itertools import pairwise

from gateway.rag.chunking import chunk_text, split_sections
from gateway.rag.embedders import hash_embed
from gateway.rag.loaders import title_of

DOC = """# Руководство

Вступление.

## Установка

Шаг один.

Шаг два.

## Настройка

### Сеть

Порт 8080.
"""


def test_sections_keep_heading_path() -> None:
    sections = split_sections(DOC)
    assert sections == [
        ("Руководство", "Вступление."),
        ("Руководство > Установка", "Шаг один.\n\nШаг два."),
        ("Руководство > Настройка > Сеть", "Порт 8080."),
    ]


def test_chunks_never_mix_sections() -> None:
    chunks = chunk_text(DOC, size=1000, overlap=100)
    assert [c.heading for c in chunks] == [
        "Руководство",
        "Руководство > Установка",
        "Руководство > Настройка > Сеть",
    ]
    assert chunks[1].for_embedding().startswith("Руководство > Установка\n")


def test_long_section_is_split_with_overlap() -> None:
    paragraphs = [f"Абзац номер {i}. " + "слово " * 30 for i in range(10)]
    chunks = chunk_text("# T\n\n" + "\n\n".join(paragraphs), size=400, overlap=80)

    assert len(chunks) > 3
    assert all(len(c.content) <= 400 + 80 for c in chunks)
    # the start of each chunk repeats the end of the previous one
    for prev, cur in pairwise(chunks):
        assert cur.content.split("\n\n")[0] in prev.content


def test_title_from_first_heading() -> None:
    assert title_of("a.md", DOC) == "Руководство"
    assert title_of("notes.md", "без заголовка") == "notes"


def test_hash_embeddings_are_normalized_and_lexical() -> None:
    a = hash_embed("документы по установке сервера")
    b = hash_embed("документ установка сервер")
    c = hash_embed("рецепт борща со сметаной")

    def cos(x: list[float], y: list[float]) -> float:
        return sum(i * j for i, j in zip(x, y, strict=True))

    assert abs(cos(a, a) - 1) < 1e-9
    assert cos(a, b) > cos(a, c)
