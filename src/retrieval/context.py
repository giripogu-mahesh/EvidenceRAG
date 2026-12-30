"""One sentence of paper-level context for the reranker.

A chunk often omits the name of the method it describes ("We used the Adam optimizer" never
says "Transformer"). The abstract sentence that introduces the method restores that link.
"""

from __future__ import annotations

import re

from src.ingestion.chunker import split_sentences
from src.schemas import Chunk

PROPOSAL = re.compile(r"\bwe (?:propose|introduce|present)\b", re.IGNORECASE)


def build_paper_context(chunks: list[Chunk]) -> dict[str, str]:
    """Map paper_id to its proposal sentence. Papers without an Abstract section get none."""
    abstracts: dict[str, list[str]] = {}
    for chunk in chunks:
        if (chunk.section or "").lower() == "abstract":
            abstracts.setdefault(chunk.paper_id, []).extend(split_sentences(chunk.text))
    return {
        paper_id: next((s for s in sentences if PROPOSAL.search(s)), sentences[0])
        for paper_id, sentences in abstracts.items()
        if sentences
    }
