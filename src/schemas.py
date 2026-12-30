"""Core data contracts shared by every EvidenceRAG module.

Trust boundary: the LLM only produces ``LLMAnswer`` (claim text, chunk IDs, quotes).
Titles, page numbers and citation markers are filled in by our code from ``Chunk``
metadata, and ``RAGResponse`` rejects any citation that does not match the evidence.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ABSTENTION_MESSAGE = "The corpus does not contain sufficient evidence to answer this question."
_INLINE_CITATION = re.compile(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*,\s*pp?\.\s*\d+[^\[\]]*\]")


def normalize_text(text: str) -> str:
    """Normalise ligatures, line-break hyphenation and whitespace for quote matching."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return " ".join(text.split())


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --- Ingestion and retrieval -------------------------------------------------


class Chunk(StrictModel):
    """A passage from exactly one page of one paper (chunks never span pages)."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1, description="Stable ID, e.g. a hash of the PDF bytes")
    paper_title: str = Field(min_length=1)
    authors: tuple[str, ...] = ()
    year: int | None = Field(default=None, ge=1950, le=2100)
    file_name: str = Field(min_length=1)
    page_number: int = Field(ge=1, description="1-based physical page in the PDF")
    page_label: str | None = Field(default=None, description="Printed page label, if different")
    section: str | None = None
    chunk_index: int = Field(ge=0, description="Position of the chunk within the paper")
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)


class RetrievedPassage(StrictModel):
    """A chunk plus the scores it collected on the way through the pipeline."""

    chunk: Chunk
    dense_score: float | None = None
    dense_rank: int | None = Field(default=None, ge=1)
    sparse_score: float | None = None
    sparse_rank: int | None = Field(default=None, ge=1)
    rrf_score: float = Field(ge=0)
    rerank_score: float | None = Field(
        default=None, ge=0, le=1, description="Sigmoid of the cross-encoder logit"
    )
    final_rank: int | None = Field(default=None, ge=1)


# --- Raw LLM output (untrusted) ----------------------------------------------
# No defaults and no extra keys, so the JSON schema suits structured output modes.


class LLMEvidence(StrictModel):
    source_id: str = Field(description="Label of the evidence block, such as E1")
    quote: str = Field(description="Text copied verbatim from that block")


class LLMClaim(StrictModel):
    # Evidence comes first so the model quotes before it writes the claim.
    evidence: list[LLMEvidence]
    text: str = Field(description="One factual sentence, without citation markers")


class LLMConflict(StrictModel):
    topic: str
    positions: list[LLMClaim]


class LLMAnswer(StrictModel):
    # Field order is generation order: the model quotes evidence first and only then decides
    # whether it was enough. Deciding up front made a small model decline answerable questions.
    claims: list[LLMClaim]
    conflicts: list[LLMConflict]
    insufficient_evidence: bool


# --- Verified response -------------------------------------------------------


class Citation(StrictModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    page_number: int = Field(ge=1)
    snippet: str = Field(min_length=10, description="Exact supporting text from the chunk")
    marker: str = ""

    @model_validator(mode="after")
    def _set_marker(self) -> Self:
        self.marker = f"[{self.paper_title}, p. {self.page_number}]"
        return self


class Claim(StrictModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_model_written_citations(self) -> Self:
        if _INLINE_CITATION.search(self.text):
            raise ValueError("claim text must not contain its own citation markers")
        return self

    def render(self) -> str:
        markers = " ".join(dict.fromkeys(c.marker for c in self.citations))
        body = self.text.rstrip(".")
        return f"{body} {markers}."


class Conflict(StrictModel):
    """Disagreeing findings on one topic, each side cited."""

    topic: str = Field(min_length=1)
    positions: list[Claim] = Field(min_length=2)

    @model_validator(mode="after")
    def _spans_multiple_papers(self) -> Self:
        if len({c.paper_id for p in self.positions for c in p.citations}) < 2:
            raise ValueError("a conflict must cite at least two different papers")
        return self


class AbstentionReason(StrEnum):
    NO_RESULTS = "no_results"
    LOW_RERANK_SCORE = "low_rerank_score"
    MODEL_DECLINED = "model_declined"
    CITATION_CHECK_FAILED = "citation_check_failed"


class RAGResponse(StrictModel):
    question: str = Field(min_length=1)
    insufficient_evidence: bool
    abstention_reason: AbstentionReason | None = None
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    passages: list[RetrievedPassage] = Field(default_factory=list)
    answer: str = Field(default="", description="Always rebuilt from claims and conflicts")
    citations: list[Citation] = Field(default_factory=list, description="Always rebuilt")
    llm_model: str | None = None
    dropped_claims: int = Field(default=0, ge=0, description="Claims that failed verification")
    latency_ms: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _enforce_grounding(self) -> Self:
        if self.insufficient_evidence:
            if self.claims or self.conflicts:
                raise ValueError("an abstention cannot carry claims or conflicts")
            if self.abstention_reason is None:
                raise ValueError("an abstention needs a reason")
            self.answer, self.citations = ABSTENTION_MESSAGE, []
            return self

        if self.abstention_reason is not None:
            raise ValueError("abstention_reason is only valid when abstaining")
        if not (self.claims or self.conflicts):
            raise ValueError("an answer needs at least one cited claim or conflict")

        chunks = {p.chunk.chunk_id: p.chunk for p in self.passages}
        all_claims = self.claims + [p for c in self.conflicts for p in c.positions]
        unique: dict[tuple[str, str], Citation] = {}
        for citation in (c for claim in all_claims for c in claim.citations):
            chunk = chunks.get(citation.chunk_id)
            if chunk is None:
                raise ValueError(f"cited chunk {citation.chunk_id!r} was not retrieved")
            if (citation.paper_id, citation.paper_title, citation.page_number) != (
                chunk.paper_id,
                chunk.paper_title,
                chunk.page_number,
            ):
                raise ValueError(f"citation metadata mismatch for {citation.chunk_id!r}")
            if normalize_text(citation.snippet) not in normalize_text(chunk.text):
                raise ValueError(f"snippet not found in chunk {citation.chunk_id!r}")
            unique[(citation.chunk_id, citation.snippet)] = citation

        lines = [claim.render() for claim in self.claims]
        for conflict in self.conflicts:
            sides = " In contrast: ".join(p.render() for p in conflict.positions)
            lines.append(f"Conflicting findings on {conflict.topic}: {sides}")
        self.answer = " ".join(lines)
        self.citations = list(unique.values())
        return self


class RetrievalResult(StrictModel):
    """Retriever output. ``passages`` cleared the threshold; ``rejected`` were reranked but did not."""

    query: str = Field(min_length=1)
    passages: list[RetrievedPassage] = Field(default_factory=list)
    rejected: list[RetrievedPassage] = Field(default_factory=list)
    abstention_reason: AbstentionReason | None = None

    @model_validator(mode="after")
    def _reason_matches_passages(self) -> Self:
        if bool(self.passages) == (self.abstention_reason is not None):
            raise ValueError("give an abstention reason exactly when no passage was accepted")
        return self


# --- Evaluation --------------------------------------------------------------


class EvalResult(StrictModel):
    """Outcome of one benchmark case. A metric left as None was not computed or does not apply."""

    question_id: str
    scenario: str
    question: str = Field(min_length=1)
    response: RAGResponse | None = None  # None when the pipeline raised an error
    ground_truth: str | None = None
    expected_abstention: bool | None = None  # None: either behaviour is acceptable
    expected_conflict: bool | None = None

    retrieval_recall: float | None = Field(default=None, ge=0, le=1)
    retrieval_precision: float | None = Field(default=None, ge=0, le=1)
    ndcg: float | None = Field(default=None, ge=0, le=1)
    mrr: float | None = Field(default=None, ge=0, le=1)
    citation_correctness: float | None = Field(default=None, ge=0, le=1)
    citation_coverage: float | None = Field(default=None, ge=0, le=1)
    paper_coverage: float | None = Field(default=None, ge=0, le=1)
    answer_correctness: float | None = Field(default=None, ge=0, le=1)
    judge_scores: dict[str, dict[str, float | None]] = Field(default_factory=dict)

    abstention_correct: bool | None = None
    conflict_correct: bool | None = None
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _score_abstention(self) -> Self:
        if self.response is not None and self.expected_abstention is not None:
            self.abstention_correct = self.expected_abstention == self.response.insufficient_evidence
        return self
