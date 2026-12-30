"""Page-by-page text extraction with layout information (PyMuPDF)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

BOLD_FONT_HINTS = ("bold", "medi", "cmbx", "black", "heavy")
SIGNED_NUMBER = re.compile(r"^[-+]\s*\d+(?:\.\d+)?$")


class IngestionError(Exception):
    """A PDF could not be turned into usable text."""


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool


@dataclass
class Page:
    number: int  # 1-based physical page
    width: float
    height: float
    blocks: list[list[Line]]  # in reading order
    label: str | None = None


@dataclass
class ParsedPDF:
    pages: list[Page]
    metadata: dict[str, str] = field(default_factory=dict)
    rotated_text: list[str] = field(default_factory=list)  # e.g. the arXiv margin stamp


def _append_raised(text: str, raised: str) -> str:
    """Write an exponent as ^n so that 10 to the power -9 is not read as "10 minus 9"."""
    token = raised.strip().replace("\u2212", "-")
    signed = SIGNED_NUMBER.match(token) and re.search(r"[\w)]$", text)
    # A bare digit is an exponent only after "10" or a one-letter variable; else it is a footnote.
    power = token.isdigit() and re.search(r"(?:(?<![\d.])10|\b[A-Za-z])$", text)
    return f"{text}^{token}" if signed or power else text + raised


def _line_text(spans: list[dict]) -> str:
    text, raised, base_size = "", "", 0.0
    for span in spans:
        if span["flags"] & 1 and span["size"] < base_size * 0.85:
            raised += span["text"]
            continue
        text = _append_raised(text, raised) + span["text"]
        raised = ""
        if span["text"].strip():
            base_size = span["size"]
    return _append_raised(text, raised)


def _merge_same_row(lines: list[Line]) -> list[Line]:
    """Join fragments on one visual row, such as a section number and its title."""
    merged: list[Line] = []
    for line in lines:
        prev = merged[-1] if merged else None
        if prev:
            overlap = min(prev.y1, line.y1) - max(prev.y0, line.y0)
            if overlap > 0.5 * (line.y1 - line.y0) and line.x0 >= prev.x1 - 1:
                prev.text = f"{prev.text} {line.text}"
                prev.x1, prev.size = line.x1, max(prev.size, line.size)
                prev.y0, prev.y1 = min(prev.y0, line.y0), max(prev.y1, line.y1)
                prev.bold = prev.bold and line.bold
                continue
        merged.append(line)
    return merged


def _reading_order(blocks: list[list[Line]], width: float) -> list[list[Line]]:
    """Order blocks for one- or two-column layouts. Full-width blocks separate regions."""
    mid, gutter = width / 2, width * 0.04
    ordered: list[list[Line]] = []
    left: list[list[Line]] = []
    right: list[list[Line]] = []
    for block in sorted(blocks, key=lambda b: (min(ln.y0 for ln in b), min(ln.x0 for ln in b))):
        x0, x1 = min(ln.x0 for ln in block), max(ln.x1 for ln in block)
        if x0 < mid - gutter and x1 > mid + gutter:
            ordered += left + right + [block]
            left, right = [], []
        elif (x0 + x1) / 2 < mid:
            left.append(block)
        else:
            right.append(block)
    return ordered + left + right


def parse_pdf(path: Path) -> ParsedPDF:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # PyMuPDF raises several unrelated types
        raise IngestionError(f"cannot open PDF: {exc}") from exc

    with doc:
        if doc.needs_pass:
            raise IngestionError("PDF is password protected")
        parsed = ParsedPDF(pages=[], metadata=dict(doc.metadata or {}))
        for index in range(doc.page_count):
            page = doc[index]
            # Text coordinates are unrotated, so measure the page the same way.
            box = page.cropbox
            blocks: list[list[Line]] = []
            for block in page.get_text("dict")["blocks"]:
                lines: list[Line] = []
                for raw in block.get("lines", []):
                    spans = [s for s in raw["spans"] if s["text"].strip()]
                    text = _line_text(raw["spans"])
                    text = " ".join(unicodedata.normalize("NFKC", text).split())
                    if not spans or not text:
                        continue
                    if raw["dir"][0] < 0.99:  # not horizontal
                        parsed.rotated_text.append(text)
                        continue
                    chars = sum(len(s["text"]) for s in spans)
                    bold_chars = sum(
                        len(s["text"])
                        for s in spans
                        if s["flags"] & 16 or any(h in s["font"].lower() for h in BOLD_FONT_HINTS)
                    )
                    x0, y0, x1, y1 = raw["bbox"]
                    size = max(s["size"] for s in spans)
                    lines.append(Line(text, x0, y0, x1, y1, size, bold=bold_chars > chars / 2))
                if lines:
                    blocks.append(_merge_same_row(lines))
            parsed.pages.append(
                Page(
                    number=index + 1,
                    width=box.width,
                    height=box.height,
                    blocks=_reading_order(blocks, box.width),
                    label=page.get_label() or None,
                )
            )

    if sum(len(ln.text) for p in parsed.pages for b in p.blocks for ln in b) < 200:
        raise IngestionError("no extractable text (scanned PDF? run OCR first)")
    return parsed
