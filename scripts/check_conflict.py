"""Does the real model spot a conflict, and ignore a non-conflict? python -m scripts.check_conflict

The two "papers" below are invented test passages. Retrieval is skipped.
"""

from __future__ import annotations

import logging
import sys

from src.config import Settings
from src.generation.llm_client import create_llm_client
from src.generation.pipeline import RAGPipeline
from src.logging_config import configure_logging
from src.schemas import Chunk, RetrievalResult, RetrievedPassage

QUESTION = "Does dropout of 0.1 improve accuracy?"
PAPER_A = "On the SST-2 task with BERT-base, dropout of 0.1 improved accuracy over no dropout."
CASES = {
    "real conflict (expect 1)": (
        "On the SST-2 task with BERT-base, dropout of 0.1 reduced accuracy compared with no dropout.",
        1,
    ),
    "different setting (expect 0)": (
        "On ImageNet with ResNet-50, dropout of 0.1 reduced accuracy compared with no dropout.",
        0,
    ),
}


class FixedRetriever:
    def __init__(self, texts: list[str]) -> None:
        self.passages = [
            RetrievedPassage(
                chunk=Chunk(
                    chunk_id=f"test-{name}",
                    paper_id=name,
                    paper_title=f"Test Paper {name}",
                    file_name=f"{name}.pdf",
                    page_number=1,
                    chunk_index=0,
                    text=text,
                    token_count=len(text.split()),
                ),
                rrf_score=0.03,
                rerank_score=0.9,
            )
            for name, text in zip("AB", texts, strict=True)
        ]

    def retrieve(self, query: str) -> RetrievalResult:
        return RetrievalResult(query=query, passages=self.passages)


def main() -> int:
    configure_logging(logging.WARNING)
    logging.getLogger("src.generation").setLevel(logging.DEBUG)  # show raw model output
    llm = create_llm_client(Settings())
    failures = 0
    for name, (paper_b, expected) in CASES.items():
        response = RAGPipeline(FixedRetriever([PAPER_A, paper_b]), llm).answer(QUESTION)
        found = len(response.conflicts)
        failures += found != expected
        reason = response.abstention_reason.value if response.abstention_reason else "answered"
        verdict = "OK" if found == expected else "WRONG"
        print(f"\n{name}: found {found} -> {verdict} ({reason})\n{response.answer}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
