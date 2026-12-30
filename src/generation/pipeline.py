"""Retrieve, generate, verify, or abstain."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from pydantic import ValidationError

from src.config import Settings
from src.generation.citation_verifier import Verification, verify
from src.generation.claim_checker import ClaimChecker
from src.generation.llm_client import GenerationError, LLMClient
from src.generation.prompts import build_user_prompt, label, system_prompt
from src.schemas import AbstentionReason, Conflict, LLMAnswer, RAGResponse, RetrievalResult

logger = logging.getLogger(__name__)


class Retriever(Protocol):
    def retrieve(self, query: str) -> RetrievalResult: ...


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, checker: ClaimChecker | None = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self.checker = checker

    def _draft(self, prompt: str) -> LLMAnswer:
        schema = LLMAnswer.model_json_schema()
        for attempt in (1, 2):
            raw = self.llm.generate(system_prompt(schema), prompt, schema)
            logger.debug("raw model output (attempt %d): %s", attempt, raw)
            try:
                return LLMAnswer.model_validate_json(raw)
            except ValidationError as exc:
                logger.warning("invalid model output (attempt %d): %s", attempt, exc)
        raise GenerationError("model did not return JSON matching the schema")

    def _check_support(self, question: str, result: Verification) -> None:
        """Drop claims whose quotes do not support them, counting each one."""
        if self.checker is None:
            return
        checker = self.checker
        kept = [c for c in result.claims if checker.keep(question, c)]
        result.dropped += len(result.claims) - len(kept)
        conflicts: list[Conflict] = []
        for conflict in result.conflicts:
            positions = [p for p in conflict.positions if checker.keep(question, p)]
            result.dropped += len(conflict.positions) - len(positions)
            if len(positions) >= 2 and len({c.paper_id for p in positions for c in p.citations}) >= 2:
                conflicts.append(Conflict(topic=conflict.topic, positions=positions))
            else:
                kept += positions  # a lone position is an ordinary claim
        result.claims, result.conflicts = kept, conflicts

    def answer(self, question: str) -> RAGResponse:
        started = time.perf_counter()
        retrieval = self.retriever.retrieve(question)

        def abstain(reason: AbstentionReason, dropped: int = 0) -> RAGResponse:
            return RAGResponse(
                question=retrieval.query,
                insufficient_evidence=True,
                abstention_reason=reason,
                passages=retrieval.passages,
                llm_model=self.llm.model_name,
                latency_ms=(time.perf_counter() - started) * 1000,
                dropped_claims=dropped,
            )

        if retrieval.abstention_reason:
            return abstain(retrieval.abstention_reason)  # the model is never called

        for index, p in enumerate(retrieval.passages):
            logger.debug(
                "%s: %s p.%d [%s] rerank=%.3f",
                label(index), p.chunk.paper_title, p.chunk.page_number, p.chunk.section, p.rerank_score or 0,
            )
        prompt = build_user_prompt(retrieval.query, retrieval.passages)
        draft = self._draft(prompt)
        if draft.insufficient_evidence:
            return abstain(AbstentionReason.MODEL_DECLINED)

        result: Verification = verify(draft, retrieval.passages, retrieval.query)
        logger.debug("verification problems: %s", result.problems)
        if result.problems and not (result.claims or result.conflicts):
            logger.info("retrying after %d failed checks", len(result.problems))
            feedback = "\n".join(result.problems)
            retry_prompt = (
                f"{prompt}\n\nYour previous answer failed these checks:\n{feedback}\n"
                "Answer again. Copy quotes exactly, and omit anything you cannot quote."
            )
            second = self._draft(retry_prompt)
            if not second.insufficient_evidence:
                result = verify(second, retrieval.passages, retrieval.query)

        self._check_support(retrieval.query, result)
        if not (result.claims or result.conflicts):
            reason = (
                AbstentionReason.CITATION_CHECK_FAILED if result.dropped else AbstentionReason.MODEL_DECLINED
            )
            return abstain(reason, result.dropped)

        return RAGResponse(
            question=retrieval.query,
            insufficient_evidence=False,
            claims=result.claims,
            conflicts=result.conflicts,
            passages=retrieval.passages,
            llm_model=self.llm.model_name,
            latency_ms=(time.perf_counter() - started) * 1000,
            dropped_claims=result.dropped,
        )


def create_pipeline(settings: Settings, retriever: Retriever, llm: LLMClient) -> RAGPipeline:
    """The pipeline with the optional checks the settings ask for."""
    return RAGPipeline(retriever, llm, ClaimChecker(llm) if settings.verify_claims else None)
