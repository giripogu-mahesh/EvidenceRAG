"""Aggregate per-case results into the numbers that are logged and compared between runs."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from src.evaluation.dataset import EvalDataset
from src.evaluation.metrics import NAMES as DETERMINISTIC
from src.schemas import EvalResult, StrictModel

JUDGED = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


class EvalReport(StrictModel):
    run_name: str
    started_at: datetime
    dataset_sha256: str
    params: dict[str, str]
    primary_judge: str | None = None
    results: list[EvalResult]
    summary: dict[str, float] = {}
    by_scenario: dict[str, dict[str, float]] = {}


def mean(values: Iterable[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def rates(results: list[EvalResult]) -> dict[str, float]:
    ran = [r for r in results if r.response is not None]
    abstained = {r.question_id: bool(r.response and r.response.insufficient_evidence) for r in ran}
    graded = [r.abstention_correct for r in ran if r.abstention_correct is not None]
    answerable = [abstained[r.question_id] for r in ran if r.expected_abstention is False]
    unanswerable = [not abstained[r.question_id] for r in ran if r.expected_abstention is True]
    conflicts = [r.conflict_correct for r in ran if r.conflict_correct is not None]
    latencies = [(r.response.latency_ms or 0) / 1000 for r in ran if r.response]
    candidates = {
        "abstention_accuracy": _rate(graded),
        "false_abstention_rate": _rate(answerable),
        "unsafe_answer_rate": _rate(unanswerable),
        "conflict_accuracy": _rate(conflicts),
        "error_rate": _rate([r.response is None for r in results]),
        "mean_latency_s": mean(latencies),
    }
    return {name: value for name, value in candidates.items() if value is not None}


def paraphrase_consistency(results: list[EvalResult], dataset: EvalDataset) -> float | None:
    """Share of paraphrases that behave like their original: same abstention, a shared paper."""
    by_id = {r.question_id: r for r in results if r.response is not None}
    outcomes = []
    for case in dataset.cases:
        if not case.paraphrase_of:
            continue
        mine, original = by_id.get(case.id), by_id.get(case.paraphrase_of)
        if not (mine and original and mine.response and original.response):
            continue
        same_abstention = mine.response.insufficient_evidence == original.response.insufficient_evidence
        papers = {c.paper_title for c in mine.response.citations}
        original_papers = {c.paper_title for c in original.response.citations}
        shares = bool(papers & original_papers) or not (papers or original_papers)
        outcomes.append(same_abstention and shares)
    return _rate(outcomes)


def _scores(results: list[EvalResult], judge: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in DETERMINISTIC:
        value = mean(getattr(r, name) for r in results)
        if value is not None:
            out[name] = value
    for name in JUDGED:
        if judge is None:
            break
        value = mean(r.judge_scores.get(judge, {}).get(name) for r in results)
        if value is not None:
            out[name] = value
    return out


def summarize(
    results: list[EvalResult], dataset: EvalDataset, judges: list[str]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Overall numbers and numbers per scenario. The first judge supplies the headline metrics."""
    primary = judges[0] if judges else None
    summary = {**_scores(results, primary), **rates(results)}
    for judge in judges:
        for name, value in _scores(results, judge).items():
            if name in JUDGED:
                summary[f"{judge}.{name}"] = value
    values = [v for r in results for scores in r.judge_scores.values() for v in scores.values()]
    if values:
        summary["judge_failure_rate"] = sum(v is None for v in values) / len(values)
    consistency = paraphrase_consistency(results, dataset)
    if consistency is not None:
        summary["paraphrase_consistency"] = consistency

    by_scenario: dict[str, dict[str, float]] = {}
    for scenario in sorted({r.scenario for r in results}):
        subset = [r for r in results if r.scenario == scenario]
        by_scenario[scenario] = {**_scores(subset, primary), **rates(subset)}
    return summary, by_scenario


def describe_misses(results: list[EvalResult]) -> list[str]:
    """One line per case whose behaviour or evidence did not match what was expected."""
    lines = []
    for r in results:
        response = r.response
        if response is None:
            lines.append(f"- {r.question_id} [{r.scenario}] ERROR: {'; '.join(r.errors)[:150]}")
            continue
        problems = []
        if r.abstention_correct is False:
            wrong = "abstained" if response.insufficient_evidence else "answered, expected abstention"
            problems.append(wrong)
        if r.conflict_correct is False:
            problems.append(f"{len(response.conflicts)} conflicts found, expected {r.expected_conflict}")
        if r.retrieval_recall is not None and r.retrieval_recall < 1:
            problems.append(f"retrieval recall {r.retrieval_recall:.2f}")
        if r.citation_correctness is not None and r.citation_correctness < 1:
            problems.append(f"citation correctness {r.citation_correctness:.2f}")
        if r.answer_correctness is not None and r.answer_correctness < 1:
            problems.append(f"answer fact coverage {r.answer_correctness:.2f}")
        if not problems:
            continue
        reason = f" ({response.abstention_reason.value})" if response.abstention_reason else ""
        detail = "; ".join(problems)
        line = f"- {r.question_id} [{r.scenario}]{reason}: {detail}"
        if not response.insufficient_evidence:
            line += f"\n    answer: {response.answer[:200]}"
            if r.citation_correctness is not None and r.citation_correctness < 1:
                for c in response.citations[:4]:
                    line += f'\n    cited p.{c.page_number}: "{c.snippet[:100]}"'
        lines.append(line)
    return lines
