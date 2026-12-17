"""Split a document into chunks for retrieval.

Markdown-aware: a chunk never mixes two sections, and it carries its heading
path ("Guide > Install"), which is embedded with the text and shown in
citations. Inside a section, paragraphs are packed up to `size` characters;
the tail of the previous chunk is repeated (`overlap`) so a fact split across
the border is still found.
"""

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


@dataclass(frozen=True)
class Chunk:
    ord: int
    heading: str
    content: str

    def for_embedding(self) -> str:
        return f"{self.heading}\n{self.content}" if self.heading else self.content


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(path), body))
        lines.clear()

    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = [*path[: level - 1], match.group(2)]
        else:
            lines.append(line)
    flush()
    return sections


def _pieces(body: str, size: int) -> list[str]:
    """Paragraphs; paragraphs longer than `size` are cut by sentences, then hard."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            pieces.append(paragraph)
            continue
        for sentence in SENTENCE_END.split(paragraph):
            while len(sentence) > size:
                pieces.append(sentence[:size])
                sentence = sentence[size:]
            if sentence:
                pieces.append(sentence)
    return pieces


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for heading, body in split_sections(text):
        current = ""
        for piece in _pieces(body, size):
            if current and len(current) + len(piece) + 2 > size:
                chunks.append(Chunk(len(chunks), heading, current))
                prefix = _tail(current, overlap)
                current = f"{prefix}\n\n{piece}" if prefix else piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
        if current:
            chunks.append(Chunk(len(chunks), heading, current))
    return chunks
