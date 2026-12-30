"""Paper-level metadata. Titles appear in citations, so their origin is recorded."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.ingestion.cleaner import body_font_size, document_vocabulary, join_text
from src.ingestion.pdf_parser import ParsedPDF

ARXIV_ID = re.compile(r"(?:arXiv:|^)(\d{2})(0[1-9]|1[0-2])\.\d{4,5}", re.IGNORECASE)
JUNK_TITLE = re.compile(r"^(untitled|microsoft word)|\.(dvi|tex|pdf|docx?)$", re.IGNORECASE)


class Override(BaseModel):
    """Manual correction for one file, read from metadata.json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None


class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    title_source: str  # override | first_page | pdf_metadata | file_name
    authors: tuple[str, ...]
    year: int | None


def load_overrides(path: Path) -> dict[str, Override]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return {name: Override.model_validate(value) for name, value in raw.items()}


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:16]


def title_from_first_page(parsed: ParsedPDF) -> str | None:
    """The largest text in the top half of page 1, if clearly larger than body text."""
    page = parsed.pages[0]
    lines = [ln for b in page.blocks for ln in b if ln.y0 < page.height / 2 and len(ln.text) > 3]
    if not lines:
        return None
    largest = max(ln.size for ln in lines)
    if largest < body_font_size(parsed.pages) * 1.15:
        return None
    title = ""
    vocabulary = document_vocabulary(parsed.pages)
    previous_bottom: float | None = None
    for line in sorted((ln for ln in lines if ln.size >= largest - 0.5), key=lambda ln: ln.y0):
        if previous_bottom is not None and line.y0 - previous_bottom > largest * 1.5:
            break
        title = join_text(title, line.text, vocabulary)
        previous_bottom = line.y1
    return title if 10 <= len(title) <= 300 else None


def extract_metadata(path: Path, parsed: ParsedPDF, override: Override | None) -> PaperMetadata:
    """Call before cleaning: it needs the untouched first page."""
    override = override or Override()
    embedded = parsed.metadata.get("title", "").strip()
    candidates = [
        ("override", override.title),
        ("first_page", title_from_first_page(parsed)),
        ("pdf_metadata", embedded if len(embedded) >= 10 and not JUNK_TITLE.search(embedded) else None),
        ("file_name", path.stem),
    ]
    source, title = next((s, t) for s, t in candidates if t)

    authors = override.authors
    if authors is None:
        raw = parsed.metadata.get("author", "")
        authors = [a.strip() for a in re.split(r";" if ";" in raw else r",| and ", raw) if a.strip()]

    year = override.year
    if year is None:
        for text in [*parsed.rotated_text, path.stem]:
            if match := ARXIV_ID.search(text):
                year = 2000 + int(match.group(1))
                break

    return PaperMetadata(
        paper_id=file_digest(path),
        title=title,
        title_source=source,
        authors=tuple(authors),
        year=year,
    )
