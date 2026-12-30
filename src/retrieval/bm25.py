"""Keyword search with BM25, rebuilt in memory from the chunks at start-up."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from src.retrieval.text import passage_text
from src.schemas import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how in is it its of on or "
    "that the their this to was we were what when which who why with".split()
)


def tokenize(text: str) -> list[str]:
    """Keep compounds such as 'low-rank' or 'gpt-3' and also index their parts."""
    tokens: list[str] = []
    for token in TOKEN.findall(text.lower()):
        parts = re.split(r"[-.]", token)
        tokens += [token, *parts] if len(parts) > 1 else [token]
    return [t for t in tokens if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build BM25 over zero chunks")
        self.ids = [c.chunk_id for c in chunks]
        documents = [tokenize(passage_text(c)) for c in chunks]
        self.vocabularies = [set(d) for d in documents]
        self.model = BM25Okapi(documents)

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self.model.get_scores(terms)
        wanted = set(terms)
        # Require a shared term: BM25 scores can be zero or negative on small corpora.
        matches = [i for i, vocabulary in enumerate(self.vocabularies) if wanted & vocabulary]
        matches.sort(key=lambda i: (-scores[i], self.ids[i]))
        return [(self.ids[i], float(scores[i])) for i in matches[:limit]]
