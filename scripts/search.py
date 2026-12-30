"""Inspect retrieval without an LLM: python -m scripts.search "your question" """

from __future__ import annotations

import argparse
import io
import logging
import sys

from src.config import Settings
from src.logging_config import configure_logging
from src.retrieval.retriever import load_retriever
from src.schemas import RetrievedPassage

logger = logging.getLogger("search")


def describe(passage: RetrievedPassage) -> str:
    chunk = passage.chunk
    return (
        f"score={passage.rerank_score:.3f}  dense#{passage.dense_rank or '-'}  "
        f"bm25#{passage.sparse_rank or '-'}  [{chunk.paper_title}, p. {chunk.page_number}]  "
        f"{chunk.section or ''}\n    {chunk.text[:250]}..."
    )


def main() -> int:
    configure_logging(logging.WARNING)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # paper symbols vs. Windows code pages
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    args = parser.parse_args()

    try:
        retriever = load_retriever(Settings())
        try:
            result = retriever.retrieve(args.question)
        finally:
            retriever.close()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    if result.abstention_reason:
        print(f"INSUFFICIENT EVIDENCE ({result.abstention_reason.value})")
        for passage in result.rejected[:3]:
            print(f"  rejected: {describe(passage)}")
    for passage in result.passages:
        print(f"{passage.final_rank}. {describe(passage)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
