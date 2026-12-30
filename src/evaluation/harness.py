"""Run every case through the pipeline, score it, and collect the results."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Protocol

from src.evaluation.dataset import EvalCase
from src.evaluation.judges import Judge
from src.evaluation.metrics import conflict_correct, deterministic_metrics
from src.schemas import EvalResult, RAGResponse

logger = logging.getLogger(__name__)


class Answerer(Protocol):
    def answer(self, question: str) -> RAGResponse: ...


class Evaluator:
    def __init__(self, pipeline: Answerer, judges: Sequence[Judge] = ()) -> None:
        self.pipeline = pipeline
        self.judges = list(judges)

    def evaluate_case(self, case: EvalCase) -> EvalResult:
        result = EvalResult(
            question_id=case.id,
            scenario=case.scenario.value,
            question=case.question,
            ground_truth=case.ground_truth,
            expected_abstention=case.expected_abstention,
            expected_conflict=case.expected_conflict,
        )
        try:
            response = self.pipeline.answer(case.question)
        except Exception as exc:  # one failing case must not end a long run
            logger.exception("%s: pipeline failed", case.id)
            result.errors.append(f"pipeline: {exc!r}")
            return result

        scores = deterministic_metrics(case, response)
        result = EvalResult(
            **{
                **result.model_dump(exclude={"abstention_correct", "created_at"}),
                **scores,
                "response": response,
                "conflict_correct": conflict_correct(case, response),
            }
        )
        if not response.insufficient_evidence:
            self._judge(case, response, result)
        return result

    def _judge(self, case: EvalCase, response: RAGResponse, result: EvalResult) -> None:
        contexts = [p.chunk.text for p in response.passages]
        for judge in self.judges:
            outcome = judge.score(case.question, response.answer, contexts, case.ground_truth)
            result.judge_scores[judge.name] = outcome.scores
            result.errors.extend(outcome.errors)

    def run(
        self, cases: Sequence[EvalCase], progress: Callable[[int, int, EvalResult], None] | None = None
    ) -> list[EvalResult]:
        results = []
        for index, case in enumerate(cases, start=1):
            results.append(self.evaluate_case(case))
            if progress:
                progress(index, len(cases), results[-1])
        return results
