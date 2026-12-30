"""Remove page furniture, repair hyphenation and label each paragraph with its section."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.ingestion.pdf_parser import Line, Page, ParsedPDF

MARGIN = 0.12
NUMBER_MARGIN = 0.2  # LaTeX footers often sit well above the page edge
# Prefixes that are far more often real compounds than syllable breaks.
COMPOUND_PREFIXES = {"self", "fine", "zero", "few"}
PAGE_NUMBER = re.compile(r"^(?:\d{1,5}|[ivxl]{1,6})$", re.IGNORECASE)
KNOWN_HEADINGS = re.compile(
    r"^(?:\d{1,2}\.?\s+|[IVX]+\.\s+)?(abstract|introduction|related work|background|method(?:s|ology)?|"
    r"experiments?|results|discussion|conclusions?|limitations|references|bibliography|"
    r"acknowledge?ments?|appendix|supplementary material)$",
    re.IGNORECASE,
)
# A bare "A " is excluded here: it would swallow titles such as "A Survey of ...".
NUMBERED_HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]+\.|[A-Z]\.|[A-Z](?:\.\d{1,2})+\.?)\s+[A-Z]"
)
APPENDIX_HEADING = re.compile(r"^(?:appendix|supplementary|[A-Z](?:\.\d{1,2})*\.?\s+[A-Z])", re.IGNORECASE)
# These are accepted in any font; other unnumbered words also occur as table headers.
UNAMBIGUOUS_HEADING = re.compile(r"^(?:abstract|references|bibliography)$", re.IGNORECASE)
SUBSECTION = re.compile(r"^(\d{1,2}|[A-Z])(?:\.\d{1,2})+\.?\s+(.+)$")
INLINE_ABSTRACT = re.compile(r"^abstract\s*[—–:.\-]\s*", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


@dataclass
class Paragraph:
    page_number: int
    page_label: str | None
    section: str | None
    text: str


def document_vocabulary(pages: list[Page]) -> set[str]:
    """Words as written inside single lines, used to tell compounds from split words."""
    return {w.lower() for p in pages for b in p.blocks for ln in b for w in WORD.findall(ln.text)}


def body_font_size(pages: list[Page]) -> float:
    sizes: Counter[float] = Counter()
    for line in (ln for p in pages for b in p.blocks for ln in b):
        sizes[round(line.size, 1)] += len(line.text)
    return sizes.most_common(1)[0][0]


def _zone(line: Line, page: Page) -> str | None:
    if line.y1 <= page.height * MARGIN:
        return "top"
    return "bottom" if line.y0 >= page.height * (1 - MARGIN) else None


def _signature(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def _is_outermost_number(line: Line, page: Page, lines: list[Line]) -> bool:
    """A bare number near the top or bottom edge with no text beyond it."""
    if line.y0 >= page.height * (1 - NUMBER_MARGIN):
        return not any(other.y0 >= line.y1 for other in lines)
    if line.y1 <= page.height * NUMBER_MARGIN:
        return not any(other.y1 <= line.y0 for other in lines)
    return False


def strip_furniture(pages: list[Page]) -> None:
    """Drop running headers, footers and page numbers in place; keep numbers as labels."""
    seen: Counter[tuple[str, str]] = Counter()
    for page in pages:
        seen.update(
            {(z, _signature(ln.text)) for b in page.blocks for ln in b if (z := _zone(ln, page))}
        )
    threshold = max(2, math.ceil(len(pages) * 0.3))

    for page in pages:
        lines = [ln for b in page.blocks for ln in b]
        doomed: set[int] = set()
        for line in lines:
            if PAGE_NUMBER.match(line.text) and _is_outermost_number(line, page, lines):
                page.label = page.label or line.text
                doomed.add(id(line))
            elif (zone := _zone(line, page)) and seen[(zone, _signature(line.text))] >= threshold:
                doomed.add(id(line))
        page.blocks = [kept for b in page.blocks if (kept := [ln for ln in b if id(ln) not in doomed])]


def join_text(left: str, right: str, vocabulary: set[str]) -> str:
    """Join two wrapped fragments, repairing a word split by a line-break hyphen."""
    head = re.search(r"([A-Za-z]+)-$", left)
    # All-capital titles wrap as "LAN-" / "GUAGE", so match the case of the first half.
    all_caps = head is not None and head.group(1).isupper() and len(head.group(1)) > 1
    tail = re.match(r"[A-Z]+" if all_caps else r"[a-z]+", right)
    if not (head and tail):
        return f"{left} {right}" if left else right
    compound = f"{head.group(1)}-{tail.group(0)}".lower()
    # Keep the hyphen only if the paper also writes this compound inside a line.
    keep = compound in vocabulary or (
        head.group(1).lower() in COMPOUND_PREFIXES and len(tail.group(0)) >= 4
    )
    return f"{left}{right}" if keep else f"{left[:-1]}{right}"


def _heading(line: Line, body: float, after_references: bool) -> str | None:
    text = line.text.rstrip(".:")
    if len(text) > 90:
        return None
    emphasised = line.bold or line.size >= body * 1.1
    if KNOWN_HEADINGS.match(text):
        larger = line.size >= body * 1.1 or (line.bold and line.size >= body * 0.98)
        if larger or text[0].isdigit() or UNAMBIGUOUS_HEADING.match(text):
            return text
        return None
    pattern = APPENDIX_HEADING if after_references else NUMBERED_HEADING
    if emphasised and (pattern.match(text) or NUMBERED_HEADING.match(text)):
        return text
    return None


def _small_caps_subheading(line: Line, body: float, section: str | None) -> str | None:
    """Subsections set in small caps (e.g. ICLR) are neither bold nor larger than body text."""
    text = line.text.rstrip(".:")
    match = SUBSECTION.match(text)
    if not (match and section and len(text) <= 90 and line.size >= body * 0.95):
        return None
    title = match.group(2)
    all_caps = re.search(r"[A-Z]{3}", title) and not re.search(r"[a-z]{2}", title)
    # The number must belong to the current section, which rules out most table rows.
    parent = section.split()[0].split(".")[0]
    return text if all_caps and match.group(1) == parent else None


def extract_paragraphs(parsed: ParsedPDF, include_references: bool = False) -> list[Paragraph]:
    strip_furniture(parsed.pages)
    body = body_font_size(parsed.pages)
    vocabulary = document_vocabulary(parsed.pages)
    paragraphs: list[Paragraph] = []
    section: str | None = None
    in_references = seen_references = False

    for page in parsed.pages:
        for block in page.blocks:
            buffer = ""
            for line in block:
                text = line.text
                heading = _heading(line, body, seen_references) or _small_caps_subheading(
                    line, body, section
                )
                if heading:
                    is_reference_head = bool(re.search(r"references|bibliography", heading, re.I))
                    emphasised = line.bold or line.size >= body * 1.1
                    # Inside the bibliography only an emphasised appendix heading ends it.
                    if not in_references or (emphasised and APPENDIX_HEADING.match(heading)):
                        if buffer and (include_references or not in_references):
                            paragraphs.append(Paragraph(page.number, page.label, section, buffer))
                        buffer = ""
                        section, in_references = heading, is_reference_head
                        seen_references = seen_references or is_reference_head
                        continue
                if INLINE_ABSTRACT.match(text):
                    if buffer and (include_references or not in_references):
                        paragraphs.append(Paragraph(page.number, page.label, section, buffer))
                    buffer = ""
                    section, text = "Abstract", INLINE_ABSTRACT.sub("", text)
                buffer = join_text(buffer, text, vocabulary)
            if buffer and (include_references or not in_references):
                paragraphs.append(Paragraph(page.number, page.label, section, buffer))

    return _stitch(paragraphs, vocabulary)


def _stitch(paragraphs: list[Paragraph], vocabulary: set[str]) -> list[Paragraph]:
    """Rejoin sentences broken across blocks, columns or (for split words) pages."""
    result: list[Paragraph] = []
    for para in paragraphs:
        prev = result[-1] if result else None
        continues = (
            prev is not None
            and prev.section == para.section
            and para.text[:1].islower()
            and not prev.text.endswith((".", "!", "?", ":"))
        )
        if prev and continues and prev.page_number == para.page_number:
            prev.text = join_text(prev.text, para.text, vocabulary)
            continue
        if prev and continues and prev.text.endswith("-"):
            # A word split across pages is completed on the page where it starts.
            word, _, rest = para.text.partition(" ")
            prev.text = join_text(prev.text, word, vocabulary)
            para.text = rest
        if para.text:
            result.append(para)
    return result
