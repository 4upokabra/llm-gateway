from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader


class UnsupportedFormat(ValueError):
    pass


TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


def extract_text(filename: str, data: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        # Each page becomes a section, so citations can point to a page.
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(f"# Page {n}\n\n{text}" for n, text in enumerate(pages, 1) if text)
    if suffix in TEXT_SUFFIXES:
        return data.decode("utf-8")
    raise UnsupportedFormat(f"unsupported file type: {suffix or filename}")


def title_of(filename: str, text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# ") and not line.startswith("# Page "):
            return line[2:].strip()
    return PurePath(filename).stem
