"""The text representation shared by the embedder, BM25 and the reranker."""

from __future__ import annotations

from src.schemas import Chunk


def passage_text(chunk: Chunk, context: str | None = None) -> str:
    """Title and section give a passage context it often lacks. Citations use chunk.text only."""
    return "\n".join(part for part in (chunk.paper_title, context, chunk.section, chunk.text) if part)
