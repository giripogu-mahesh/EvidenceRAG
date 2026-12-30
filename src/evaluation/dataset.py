"""Evaluation cases. Gold evidence is phrases, not page numbers, so it survives re-chunking."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from src.generation.citation_verifier import LOOKALIKES
from src.schemas import Chunk, StrictModel, normalize_text


class Scenario(StrEnum):
    DIRECT_FACTUAL = "direct_factual"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"
    CONFLICTING = "conflicting"
    MULTI_HOP = "multi_hop"
    PARAPHRASE = "paraphrase"


class EvidenceGroup(StrictModel):
    """One piece of evidence an ideal answer needs: a paper and any one of these phrases."""

    paper: str = Field(min_length=3, description="Substring of the paper title, any case")
    phrases: list[str] = Field(min_length=1)

    @field_validator("phrases")
    @classmethod
    def _phrases_are_specific(cls, phrases: list[str]) -> list[str]:
        if any(len(p.strip()) < 3 for p in phrases):
            raise ValueError("phrases must have at least 3 characters")
        return phrases


class EvalCase(StrictModel):
    id: str = Field(min_length=1)
    scenario: Scenario
    corpus: Literal["real", "synthetic"] = "real"
    question: str = Field(min_length=5)
    ground_truth: str | None = None
    expected_abstention: bool | None = Field(
        default=None, description="True, False, or None when both behaviours are acceptable"
    )
    expected_conflict: bool | None = None
    evidence: list[EvidenceGroup] = Field(default_factory=list)
    expected_papers: list[str] = Field(default_factory=list, description="Papers a good answer cites")
    answer_facts: list[list[str]] = Field(
        default_factory=list,
        description="Facts a correct answer states. Each inner list holds alternatives for one fact.",
    )
    paraphrase_of: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.scenario is Scenario.UNANSWERABLE:
            if self.expected_abstention is not True or self.evidence:
                raise ValueError("unanswerable cases must expect abstention and have no evidence")
        elif self.expected_abstention is True:
            raise ValueError("only unanswerable cases may expect abstention")
        if self.expected_abstention is not True and not (self.evidence and self.ground_truth):
            raise ValueError("answerable cases need ground_truth and at least one evidence group")
        if self.answer_facts and self.expected_abstention is True:
            raise ValueError("unanswerable cases have no answer facts")
        if any(not group or any(not t.strip() for t in group) for group in self.answer_facts):
            raise ValueError("each answer fact needs at least one non-empty alternative")
        if (self.scenario is Scenario.PARAPHRASE) != (self.paraphrase_of is not None):
            raise ValueError("paraphrase_of is required for, and only for, paraphrase cases")
        if self.scenario is Scenario.CONFLICTING and self.expected_conflict is None:
            raise ValueError("conflicting cases must set expected_conflict")
        return self


class EvalDataset(StrictModel):
    description: str = ""
    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        ids = [c.id for c in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("case ids must be unique")
        for case in self.cases:
            if case.paraphrase_of and case.paraphrase_of not in ids:
                raise ValueError(f"{case.id}: paraphrase_of {case.paraphrase_of!r} does not exist")
        return self

    def missing_scenarios(self) -> list[Scenario]:
        present = {c.scenario for c in self.cases}
        return [s for s in Scenario if s not in present]


def load_dataset(path: Path) -> EvalDataset:
    return EvalDataset.model_validate(json.loads(path.read_text(encoding="utf-8-sig")))


def dataset_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def canonical(text: str) -> str:
    return normalize_text(text).translate(LOOKALIKES).lower()


def chunk_matches(chunk: Chunk, group: EvidenceGroup) -> bool:
    if canonical(group.paper) not in canonical(chunk.paper_title):
        return False
    text = canonical(chunk.text)
    return any(canonical(phrase) in text for phrase in group.phrases)


def unmatched_groups(cases: list[EvalCase], chunks: list[Chunk]) -> list[str]:
    """Describe every evidence group that no chunk of the corpus satisfies."""
    problems = []
    for case in cases:
        for group in case.evidence:
            if not any(chunk_matches(c, group) for c in chunks):
                problems.append(f"{case.id}: no chunk of {group.paper!r} contains any of {group.phrases}")
    return problems


def has_fact(text: str, alternatives: list[str]) -> bool:
    """Whole-word match of any alternative. A trailing * allows any word ending ("freez*")."""
    haystack = canonical(text)
    for term in alternatives:
        needle = canonical(term).strip()
        wildcard = needle.endswith("*")
        pattern = r"(?<![a-z0-9.])" + re.escape(needle.rstrip("*")) + ("" if wildcard else r"(?![a-z0-9])")
        if re.search(pattern, haystack):
            return True
    return False
