"""Run ingestion: python -m scripts.ingest [--pdf-dir DIR] [--out-dir DIR]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import Settings
from src.ingestion.chunker import Chunker, huggingface_token_counter
from src.ingestion.pipeline import ingest_directory
from src.logging_config import configure_logging

logger = logging.getLogger("ingest")


def main() -> int:
    configure_logging()
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=settings.pdf_dir)
    parser.add_argument("--out-dir", type=Path, default=settings.processed_dir)
    args = parser.parse_args()

    try:
        chunker = Chunker(
            huggingface_token_counter(settings.embedding_model),
            settings.chunk_max_tokens,
            settings.chunk_overlap_tokens,
        )
        report = ingest_directory(
            args.pdf_dir, args.out_dir, chunker, settings.include_references
        )
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    ok = sum(p.status == "ok" for p in report.papers)
    logger.info("ingested %d papers, %d failed", ok, len(report.failed))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
