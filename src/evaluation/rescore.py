"""Recompute the deterministic metrics of a stored run against the current dataset.

The model's answers are kept as they were. Only the scoring is redone, so a label or metric
change does not require running the models again.
"""

from __future__ import annotations

from src.evaluation.dataset import EvalDataset
from src.evaluation.metrics import conflict_correct, deterministic_metrics
from src.evaluation.report import EvalReport, summarize
from src.schemas import EvalResult


def rescore(report: EvalReport, dataset: EvalDataset, dataset_sha256: str) -> EvalReport:
    cases = {c.id: c for c in dataset.cases}
    results: list[EvalResult] = []
    for old in report.results:
        case = cases.get(old.question_id)
        if case is None:
            continue
        if old.question != case.question:
            raise ValueError(f"Question changed for {case.id}. Run this case again.")
        if old.response is None:
            results.append(old)  # retain pipeline failures in the error-rate denominator
            continue
        fields = old.model_dump(exclude={"abstention_correct"})
        fields.update(
            deterministic_metrics(case, old.response),
            scenario=case.scenario.value,
            ground_truth=case.ground_truth,
            expected_abstention=case.expected_abstention,
            expected_conflict=case.expected_conflict,
            conflict_correct=conflict_correct(case, old.response),
            response=old.response,
        )
        results.append(EvalResult(**fields))
    judges = sorted({name for r in results for name in r.judge_scores})
    if report.primary_judge in judges:
        judges.remove(report.primary_judge)
        judges.insert(0, report.primary_judge)
    summary, by_scenario = summarize(results, dataset, judges)
    params = {**report.params, "rescored_dataset_sha256": dataset_sha256}
    return report.model_copy(
        update={
            "run_name": f"{report.run_name} (rescored)",
            "dataset_sha256": dataset_sha256,
            "params": params,
            "results": results,
            "summary": summary,
            "by_scenario": by_scenario,
        }
    )
