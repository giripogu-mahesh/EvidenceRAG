from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.ingestion.chunker import Chunker, split_sentences
from src.ingestion.cleaner import _heading, _small_caps_subheading, join_text
from src.ingestion.metadata import load_overrides
from src.ingestion.pdf_parser import Line
from src.ingestion.pipeline import ingest_directory, load_chunks

TITLE = "A Study of Sparse Attention"


def words(text: str) -> int:
    return len(text.split())


def make_paper(path: Path) -> None:
    doc = pymupdf.open()
    for number in range(1, 4):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 40), "Preprint under review", fontsize=8)
        page.insert_text((303, 665), str(number), fontsize=9)
        if number == 1:
            page.insert_text((72, 100), TITLE, fontsize=18)
            page.insert_text((72, 150), "1 Introduction", fontsize=12, fontname="hebo")
            page.insert_text((72, 175), "Left column starts here and the regulari-", fontsize=10)
            page.insert_text((72, 187), "zation term is applied to every layer.", fontsize=10)
            page.insert_text((330, 175), "Right column follows the left column.", fontsize=10)
        elif number == 2:
            page.insert_text((72, 100), "2 Results", fontsize=12, fontname="hebo")
            for row in range(12):
                text = f"Finding number {row} shows that sparse attention lowers memory use."
                page.insert_text((72, 130 + 14 * row), text, fontsize=10)
        else:
            page.insert_text((72, 100), "References", fontsize=12, fontname="hebo")
            page.insert_text((72, 125), "[1] A. Author. Some cited work. 2020.", fontsize=10)
            page.insert_text((72, 200), "A Extra Experiments", fontsize=12, fontname="hebo")
            appendix = "The appendix reports more ablation results for every model."
            page.insert_text((72, 225), appendix, fontsize=10)
    doc.save(path)


def test_end_to_end(tmp_path: Path) -> None:
    pdfs, out = tmp_path / "pdfs", tmp_path / "out"
    pdfs.mkdir()
    make_paper(pdfs / "2401.01234.pdf")
    (pdfs / "broken.pdf").write_bytes(b"not a pdf")

    report = ingest_directory(pdfs, out, Chunker(words, max_tokens=50, overlap_tokens=15))
    chunks = load_chunks(out / "chunks.jsonl")
    everything = " ".join(c.text for c in chunks)

    assert [p.status for p in report.papers] == ["ok", "failed"]
    assert {c.paper_title for c in chunks} == {TITLE}
    assert {c.file_name for c in chunks} == {"2401.01234.pdf"}
    assert {c.page_number for c in chunks} == {1, 2, 3}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].year == 2024
    assert chunks[0].section != TITLE
    assert "regularization" in everything
    assert everything.index("Left column") < everything.index("Right column")
    assert "Preprint under review" not in everything
    assert "Some cited work" not in everything
    assert "more ablation results" in everything
    assert chunks[0].page_label == "1"
    results = [c for c in chunks if c.section == "2 Results"]
    assert len(results) > 1 and all(c.page_number == 2 for c in results)
    assert split_sentences(results[0].text)[-1] in results[1].text  # overlap
    assert all(c.token_count <= 50 for c in chunks)


@pytest.mark.parametrize(
    ("vocabulary", "expected"),
    [(set(), "a multimodal"), ({"multi-modal"}, "a multi-modal")],
)
def test_dehyphenation(vocabulary: set[str], expected: str) -> None:
    assert join_text("a multi-", "modal", vocabulary) == expected


def test_compound_prefix_keeps_hyphen() -> None:
    assert join_text("a fine-", "tuned", set()) == "a fine-tuned"


def test_all_caps_title_hyphenation() -> None:
    assert join_text("LARGE LAN-", "GUAGE MODELS", set()) == "LARGE LANGUAGE MODELS"
    assert join_text("LOW-", "RANK", {"low-rank"}) == "LOW-RANK"


def test_overrides_accept_byte_order_mark(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    path.write_text('{"a.pdf": {"title": "T"}}', encoding="utf-8-sig")
    assert load_overrides(path)["a.pdf"].title == "T"


def line(text: str, size: float = 10.0, bold: bool = False) -> Line:
    return Line(text, 72, 100, 300, 112, size, bold)


def test_table_header_is_not_a_section() -> None:
    assert _heading(line("Method", size=9), 10, False) is None
    assert _heading(line("Method"), 10, False) is None
    assert _heading(line("Method", size=12), 10, False) == "Method"


def test_small_caps_subsection() -> None:
    found = _small_caps_subheading(line("4.1 LOW-RANK MATRICES"), 10, "4 OUR METHOD")
    assert found == "4.1 LOW-RANK MATRICES"
    assert _small_caps_subheading(line("90.2 BERT"), 10, "4 OUR METHOD") is None
    assert _small_caps_subheading(line("4.1 times faster than BERT"), 10, "4 OUR METHOD") is None


def test_abbreviations_do_not_split() -> None:
    assert len(split_sentences("Smith et al. Show gains. We agree.")) == 2


def test_oversized_sentence_is_cut() -> None:
    pieces = Chunker(words, max_tokens=10, overlap_tokens=3).split("word " * 35)
    assert len(pieces) > 1 and all(words(p) <= 10 for p in pieces)
