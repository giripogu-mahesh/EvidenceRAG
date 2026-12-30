"""Deterministic metrics: no LLM is involved, so they are cheap and repeatable."""

from __future__ import annotations

from math import log2

from src.evaluation.dataset import EvalCase, canonical, chunk_matches, has_fact
from src.schemas import RAGResponse

NAMES = (
    "retrieval_recall",
    "retrieval_precision",
    "mrr",
    "ndcg",
    "citation_correctness",
    "citation_coverage",
    "paper_coverage",
    "answer_correctness",
)


def _fraction(hits: int, total: int) -> float:
    return hits / total


def deterministic_metrics(case: EvalCase, response: RAGResponse) -> dict[str, float | None]:
    """Retrieval and citation metrics for one answered or abstained response."""
    metrics: dict[str, float | None] = dict.fromkeys(NAMES)
    groups = case.evidence
    chunks = [p.chunk for p in response.passages]

    if groups:
        matrix = [[chunk_matches(chunk, group) for group in groups] for chunk in chunks]
        covered = sum(any(row[j] for row in matrix) for j in range(len(groups)))
        metrics["retrieval_recall"] = _fraction(covered, len(groups))
        metrics["mrr"] = next((1 / (i + 1) for i, row in enumerate(matrix) if any(row)), 0.0)
        # Binary relevance within the returned list. Recall separately scores missing evidence.
        gains = [int(any(row)) for row in matrix]
        dcg = sum(g / log2(i + 2) for i, g in enumerate(gains))
        ideal = sum(1 / log2(i + 2) for i in range(sum(gains)))
        metrics["ndcg"] = dcg / ideal if ideal else 0.0
        if chunks:
            metrics["retrieval_precision"] = _fraction(sum(any(row) for row in matrix), len(chunks))

    if case.answer_facts:
        # Citation markers carry page numbers, so match against the claims' own words.
        claims = [*response.claims, *(p for c in response.conflicts for p in c.positions)]
        text = " ".join(c.text for c in claims)
        if not response.insufficient_evidence:
            found = sum(has_fact(text, group) for group in case.answer_facts)
            metrics["answer_correctness"] = _fraction(found, len(case.answer_facts))
        elif case.expected_abstention is False:
            metrics["answer_correctness"] = 0.0  # a needless abstention answers nothing

    if response.insufficient_evidence or not response.citations:
        return metrics

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    cited = list({c.chunk_id: by_id[c.chunk_id] for c in response.citations}.values())
    if groups:
        correct = sum(any(chunk_matches(chunk, g) for g in groups) for chunk in cited)
        metrics["citation_correctness"] = _fraction(correct, len(cited))
        reached = sum(any(chunk_matches(chunk, g) for chunk in cited) for g in groups)
        metrics["citation_coverage"] = _fraction(reached, len(groups))
    if case.expected_papers:
        titles = [canonical(c.paper_title) for c in response.citations]
        found = sum(any(canonical(p) in title for title in titles) for p in case.expected_papers)
        metrics["paper_coverage"] = _fraction(found, len(case.expected_papers))
    return metrics


def conflict_correct(case: EvalCase, response: RAGResponse) -> bool | None:
    if case.expected_conflict is None:
        return None
    return bool(response.conflicts) == case.expected_conflict
