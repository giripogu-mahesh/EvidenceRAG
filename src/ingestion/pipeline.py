"""Turn a folder of PDFs into chunks.jsonl and manifest.json."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.ingestion.chunker import Chunker
from src.ingestion.cleaner import extract_paragraphs
from src.ingestion.metadata import Override, PaperMetadata, extract_metadata, load_overrides
from src.ingestion.pdf_parser import IngestionError, parse_pdf
from src.schemas import Chunk

logger = logging.getLogger(__name__)


class PaperRecord(BaseModel):
    file_name: str
    status: Literal["ok", "duplicate", "failed"]
    paper_id: str | None = None
    paper_title: str | None = None
    title_source: str | None = None
    pages: int = 0
    chunks: int = 0
    error: str | None = None


class IngestReport(BaseModel):
    papers: list[PaperRecord]

    @property
    def failed(self) -> list[PaperRecord]:
        return [p for p in self.papers if p.status == "failed"]


def ingest_pdf(
    path: Path,
    chunker: Chunker,
    override: Override | None = None,
    include_references: bool = False,
) -> tuple[PaperMetadata, int, list[Chunk]]:
    """Return metadata, page count and chunks for one PDF."""
    parsed = parse_pdf(path)
    paper = extract_metadata(path, parsed, override)  # before cleaning mutates the pages
    paragraphs = extract_paragraphs(parsed, include_references)
    chunks = chunker.chunk(paragraphs, paper, path.name)
    if not chunks:
        raise IngestionError("no chunks produced")
    return paper, len(parsed.pages), chunks


def _write_atomic(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def ingest_directory(
    pdf_dir: Path, out_dir: Path, chunker: Chunker, include_references: bool = False
) -> IngestReport:
    """Ingest every PDF in pdf_dir. One bad file is recorded and does not stop the run."""
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")
    paths = sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    if not paths:
        raise FileNotFoundError(f"no PDF files in {pdf_dir}")

    overrides = load_overrides(pdf_dir / "metadata.json")
    records: list[PaperRecord] = []
    all_chunks: list[Chunk] = []
    seen: set[str] = set()

    for path in paths:
        try:
            paper, pages, chunks = ingest_pdf(
                path, chunker, overrides.get(path.name), include_references
            )
        except IngestionError as exc:
            logger.error("%s: %s", path.name, exc)
            records.append(PaperRecord(file_name=path.name, status="failed", error=str(exc)))
            continue
        except Exception as exc:
            logger.exception("%s: unexpected ingestion error", path.name)
            records.append(PaperRecord(file_name=path.name, status="failed", error=repr(exc)))
            continue

        duplicate = paper.paper_id in seen
        records.append(
            PaperRecord(
                file_name=path.name,
                status="duplicate" if duplicate else "ok",
                paper_id=paper.paper_id,
                paper_title=paper.title,
                title_source=paper.title_source,
                pages=pages,
                chunks=0 if duplicate else len(chunks),
            )
        )
        if not duplicate:
            seen.add(paper.paper_id)
            all_chunks.extend(chunks)
            logger.info("%s: %d pages, %d chunks, %r", path.name, pages, len(chunks), paper.title)
            if paper.title_source == "file_name":
                logger.warning("%s: no title found; add one to metadata.json", path.name)

    report = IngestReport(papers=records)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_dir / "chunks.jsonl", "".join(c.model_dump_json() + "\n" for c in all_chunks))
    _write_atomic(out_dir / "manifest.json", report.model_dump_json(indent=2))
    return report


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as handle:
        return [Chunk.model_validate_json(line) for line in handle if line.strip()]
