from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.evaluation.dataset import (
    EvalCase,
    EvalDataset,
    EvidenceGroup,
    Scenario,
    load_dataset,
    unmatched_groups,
)
from src.evaluation.harness import Evaluator
from src.evaluation.judges import DeepEvalJudge, JudgeResult, RagasJudge, StructuredOllama
from src.evaluation.metrics import deterministic_metrics
from src.evaluation.report import EvalReport, describe_misses, summarize
from src.evaluation.synthetic import write_corpus
from src.evaluation.tracking import log_report
from src.ingestion.chunker import Chunker
from src.ingestion.pipeline import ingest_directory, load_chunks
from src.schemas import (
    AbstentionReason,
    Chunk,
    Citation,
    Claim,
    RAGResponse,
    RetrievedPassage,
)
from tests.evaluation.fake_ollama import fake_ollama

DATASET = Path(__file__).parents[2] / "data" / "eval" / "dataset.json"
ADAM = "We used the Adam optimizer with warmup_steps = 4000 during training."
GPU = "We trained our models on one machine with 8 NVIDIA P100 GPUs."


def words(text: str) -> int:
    return len(text.split())


def passage(paper: str, page: int, text: str) -> RetrievedPassage:
    chunk = Chunk(
        chunk_id=f"{paper}-{page}",
        paper_id=paper,
        paper_title=f"Paper {paper}",
        file_name=f"{paper}.pdf",
        page_number=page,
        chunk_index=page,
        text=text,
        token_count=12,
    )
    return RetrievedPassage(chunk=chunk, rrf_score=0.1, rerank_score=0.9)


def answered(passages: list[RetrievedPassage], cited: list[int]) -> RAGResponse:
    citations = [
        Citation(
            chunk_id=passages[i].chunk.chunk_id,
            paper_id=passages[i].chunk.paper_id,
            paper_title=passages[i].chunk.paper_title,
            page_number=passages[i].chunk.page_number,
            snippet=passages[i].chunk.text[:30],
        )
        for i in cited
    ]
    return RAGResponse(
        question="q",
        insufficient_evidence=False,
        claims=[Claim(text="An answer.", citations=citations)],
        passages=passages,
        latency_ms=1000,
    )


def abstained() -> RAGResponse:
    return RAGResponse(
        question="q",
        insufficient_evidence=True,
        abstention_reason=AbstentionReason.MODEL_DECLINED,
        latency_ms=500,
    )


def case(id: str, scenario: Scenario = Scenario.DIRECT_FACTUAL, **kw: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": id,
        "scenario": scenario,
        "question": "What optimizer was used?",
        "ground_truth": "Adam.",
        "expected_abstention": False,
        "evidence": [EvidenceGroup(paper="Paper A", phrases=["Adam optimizer"])],
    }
    return EvalCase(**{**base, **kw})


def test_shipped_dataset_covers_all_six_scenarios() -> None:
    dataset = load_dataset(DATASET)
    assert dataset.missing_scenarios() == []
    for scenario in Scenario:
        assert sum(c.scenario is scenario for c in dataset.cases) >= 3
    assert all(c.expected_abstention for c in dataset.cases if c.scenario is Scenario.UNANSWERABLE)
    assert {c.corpus for c in dataset.cases if c.scenario is Scenario.CONFLICTING} == {"synthetic"}


@pytest.mark.parametrize(
    "bad",
    [
        {"scenario": Scenario.UNANSWERABLE, "expected_abstention": True},  # unanswerable with evidence
        {"evidence": []},  # answerable without evidence
        {"scenario": Scenario.PARAPHRASE},  # paraphrase without a source case
        {"scenario": Scenario.CONFLICTING},  # conflict case without expected_conflict
        {"expected_abstention": True},  # abstention outside the unanswerable scenario
    ],
)
def test_invalid_cases_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        case("x", **bad)


def test_dataset_rejects_dangling_paraphrase_reference() -> None:
    with pytest.raises(ValidationError):
        EvalDataset(cases=[case("a", Scenario.PARAPHRASE, paraphrase_of="missing")])


def test_synthetic_corpus_supports_its_cases(tmp_path: Path) -> None:
    write_corpus(tmp_path / "pdfs")
    report = ingest_directory(tmp_path / "pdfs", tmp_path / "out", Chunker(words, 120, 20))
    assert [p.status for p in report.papers] == ["ok", "ok", "ok"]
    chunks = load_chunks(tmp_path / "out" / "chunks.jsonl")
    assert {c.paper_title[-19:] for c in chunks} == {f"(Synthetic Paper {x})" for x in "ABC"}
    synthetic = [c for c in load_dataset(DATASET).cases if c.corpus == "synthetic"]
    assert len(synthetic) == 3 and unmatched_groups(synthetic, chunks) == []


def test_deterministic_metrics() -> None:
    gold = case("a", evidence=[
        EvidenceGroup(paper="Paper A", phrases=["Adam optimizer"]),
        EvidenceGroup(paper="Paper B", phrases=["8 NVIDIA P100 GPUs"]),
    ], expected_papers=["Paper A", "Paper B"])
    passages = [passage("A", 1, "Unrelated text about dropout."), passage("A", 2, ADAM), passage("B", 3, GPU)]

    both = deterministic_metrics(gold, answered(passages, cited=[1, 2]))
    assert both["retrieval_recall"] == 1.0
    assert both["retrieval_precision"] == pytest.approx(2 / 3)
    assert both["mrr"] == pytest.approx(0.5)
    assert both["ndcg"] == pytest.approx(0.6934264)
    assert both["citation_correctness"] == 1.0 and both["citation_coverage"] == 1.0
    assert both["paper_coverage"] == 1.0

    wrong = deterministic_metrics(gold, answered(passages, cited=[0, 1]))
    assert wrong["citation_correctness"] == 0.5 and wrong["citation_coverage"] == 0.5
    assert wrong["paper_coverage"] == 0.5

    refused = deterministic_metrics(gold, abstained())
    assert refused["retrieval_recall"] == 0.0 and refused["citation_correctness"] is None


class ScriptedPipeline:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses

    def answer(self, question: str) -> RAGResponse:
        outcome = self.responses[question]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[no-any-return]


class FixedJudge:
    name = "fixed"

    def score(self, question: str, answer: str, contexts: list[str], reference: str | None) -> JudgeResult:
        return JudgeResult({"faithfulness": 0.8, "answer_relevancy": 0.6, "context_precision": None})


def test_harness_and_summary() -> None:
    good = [passage("A", 1, ADAM)]
    cases = [
        case("direct", question="Which optimizer?"),
        case("direct-para", Scenario.PARAPHRASE, question="Which algorithm?", paraphrase_of="direct"),
        case("missed", question="Which hardware?"),
        case("none", Scenario.UNANSWERABLE, question="Boiling point of ethanol?", ground_truth=None,
             expected_abstention=True, evidence=[]),
        case("leak", Scenario.UNANSWERABLE, question="Carbon emissions of training?", ground_truth=None,
             expected_abstention=True, evidence=[]),
        case("boom", question="Which crash?"),
    ]
    pipeline = ScriptedPipeline({
        "Which optimizer?": answered(good, [0]),
        "Which algorithm?": answered(good, [0]),
        "Which hardware?": abstained(),
        "Boiling point of ethanol?": abstained(),
        "Carbon emissions of training?": answered(good, [0]),
        "Which crash?": RuntimeError("model offline"),
    })
    results = Evaluator(pipeline, [FixedJudge()]).run(cases)
    by_id = {r.question_id: r for r in results}

    assert by_id["boom"].response is None and "model offline" in by_id["boom"].errors[0]
    assert by_id["direct"].judge_scores["fixed"]["faithfulness"] == 0.8
    assert by_id["missed"].judge_scores == {}  # abstentions are not judged

    summary, per_scenario = summarize(results, EvalDataset(cases=cases), ["fixed"])
    assert summary["abstention_accuracy"] == pytest.approx(3 / 5)
    assert summary["false_abstention_rate"] == pytest.approx(1 / 3)
    assert summary["unsafe_answer_rate"] == 0.5
    assert summary["error_rate"] == pytest.approx(1 / 6)
    assert summary["paraphrase_consistency"] == 1.0
    assert summary["faithfulness"] == pytest.approx(0.8)
    assert summary["fixed.answer_relevancy"] == pytest.approx(0.6)
    assert summary["judge_failure_rate"] == pytest.approx(1 / 3)  # context_precision came back None
    assert per_scenario["unanswerable"]["unsafe_answer_rate"] == 0.5


def test_misses_are_described() -> None:
    cases = [case("ok", question="Which optimizer?"), case("late", question="Which hardware?")]
    pipeline = ScriptedPipeline({
        "Which optimizer?": answered([passage("A", 1, ADAM)], [0]),
        "Which hardware?": abstained(),
    })
    lines = describe_misses(Evaluator(pipeline).run(cases))
    assert len(lines) == 1
    assert "late" in lines[0] and "model_declined" in lines[0] and "abstained" in lines[0]


def test_mlflow_logging(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    import mlflow
    from mlflow.tracking import MlflowClient

    cases = [case("direct", question="Which optimizer?")]
    pipeline = ScriptedPipeline({"Which optimizer?": answered([passage("A", 1, ADAM)], [0])})
    results = Evaluator(pipeline, [FixedJudge()]).run(cases)
    summary, by_scenario = summarize(results, EvalDataset(cases=cases), ["fixed"])
    report = EvalReport(
        run_name="t", started_at=results[0].created_at, dataset_sha256="abc", params={"k": "v"},
        primary_judge="fixed", results=results, summary=summary, by_scenario=by_scenario,
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id = log_report(report, uri, "test", tmp_path / "artifacts", DATASET)

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    metrics = client.get_run(run_id).data.metrics
    expected = ["faithfulness", "answer_relevancy", "citation_correctness"]
    for name in [*expected, "scenario.direct_factual.faithfulness"]:
        assert name in metrics, name
    names = {a.path for a in client.list_artifacts(run_id)}
    assert {"report.json", "cases.json", "dataset.json"} <= names


def test_judges_run_against_a_model_server() -> None:
    pytest.importorskip("deepeval")
    pytest.importorskip("ragas")
    from ragas.embeddings import BaseRagasEmbedding

    class Embeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **_: Any) -> list[float]:
            return [float(len(text) % 7), 1.0, 0.5]

        async def aembed_text(self, text: str, **_: Any) -> list[float]:
            return self.embed_text(text)

    contexts = [ADAM, "Dropout of 0.1 was used."]
    with fake_ollama() as (host, requests):
        model = StructuredOllama(host, "m", 8192)
        for judge in (RagasJudge(model, Embeddings()), DeepEvalJudge(model)):
            result = judge.score("Which optimizer?", "Adam was used.", contexts, "The Adam optimizer.")
            assert result.errors == [], result.errors
            assert set(result.scores) == {
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            }
            assert all(v is not None and 0 <= v <= 1 for v in result.scores.values())
        assert all(isinstance(r["format"], dict) for r in requests)  # schema enforced on every call


def test_paraphrase_consistency_compares_papers_not_pages() -> None:
    cases = [case("orig", question="Which optimizer?"),
             case("para", Scenario.PARAPHRASE, question="Which algorithm?", paraphrase_of="orig")]
    pipeline = ScriptedPipeline({
        "Which optimizer?": answered([passage("A", 1, ADAM)], [0]),
        "Which algorithm?": answered([passage("A", 7, ADAM)], [0]),  # same paper, different page
    })
    results = Evaluator(pipeline).run(cases)
    summary, _ = summarize(results, EvalDataset(cases=cases), [])
    assert summary["paraphrase_consistency"] == 1.0


def said(text: str, passages: list[RetrievedPassage]) -> RAGResponse:
    """An answered response whose single claim says `text`."""
    p = passages[0]
    citation = Citation(
        chunk_id=p.chunk.chunk_id,
        paper_id=p.chunk.paper_id,
        paper_title=p.chunk.paper_title,
        page_number=p.chunk.page_number,
        snippet=p.chunk.text[:30],
    )
    return RAGResponse(
        question="q",
        insufficient_evidence=False,
        claims=[Claim(text=text, citations=[citation])],
        passages=passages,
        latency_ms=1000,
    )


def test_fact_matching_uses_whole_words() -> None:
    from src.evaluation.dataset import has_fact

    assert has_fact("The Adam optimizer was used.", ["adam"])
    assert not has_fact("They used AdamW.", ["adam"]) and has_fact("They used AdamW.", ["adamw"])
    assert has_fact("It used 8 GPUs.", ["8"]) and not has_fact("It scored 0.8 and 28.4.", ["8"])
    assert has_fact("LoRA freezes the weights.", ["freez*"])
    assert has_fact("About 10,000× fewer parameters.", ["10,000"])


def test_answer_correctness_counts_stated_facts_and_ignores_page_numbers() -> None:
    gold = case("a", answer_facts=[["adam"], ["warmup"]])
    passages = [passage("A", 8, ADAM)]
    full = deterministic_metrics(gold, said("Adam was used with warmup.", passages))
    half = deterministic_metrics(gold, said("Adam was used.", passages))
    assert full["answer_correctness"] == 1.0 and half["answer_correctness"] == 0.5
    pages = case("b", answer_facts=[["8"]])
    assert deterministic_metrics(pages, said("A number was given.", passages))["answer_correctness"] == 0.0

    assert deterministic_metrics(gold, abstained())["answer_correctness"] == 0.0
    either = case("c", expected_abstention=None, answer_facts=[["adam"]])
    assert deterministic_metrics(either, abstained())["answer_correctness"] is None


def test_rescoring_changes_scores_but_keeps_answers_and_judge_scores() -> None:
    old_case = case("c1", question="Which optimizer?")
    passages = [passage("A", 1, ADAM)]
    pipeline = ScriptedPipeline({"Which optimizer?": said("Adam was used.", passages)})
    results = Evaluator(pipeline, [FixedJudge()]).run([old_case])
    summary, by_scenario = summarize(results, EvalDataset(cases=[old_case]), ["fixed"])
    report = EvalReport(
        run_name="r", started_at=results[0].created_at, dataset_sha256="old", params={},
        primary_judge="fixed", results=results, summary=summary, by_scenario=by_scenario,
    )
    assert report.summary["retrieval_recall"] == 1.0

    stricter = case(
        "c1", question="Which optimizer?", answer_facts=[["adam"], ["sgd"]],
        evidence=[EvidenceGroup(paper="Paper A", phrases=["a phrase that is not there"])],
    )
    from src.evaluation.rescore import rescore

    fresh = rescore(report, EvalDataset(cases=[stricter]), "new")
    assert fresh.run_name == "r (rescored)" and fresh.dataset_sha256 == "new"
    assert fresh.summary["retrieval_recall"] == 0.0 and fresh.summary["answer_correctness"] == 0.5
    assert fresh.summary["faithfulness"] == pytest.approx(0.8)  # judge scores are kept
    assert fresh.results[0].response == report.results[0].response


def test_a_logged_report_can_be_loaded_back(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from src.evaluation.tracking import load_report

    cases = [case("direct", question="Which optimizer?")]
    pipeline = ScriptedPipeline({"Which optimizer?": answered([passage("A", 1, ADAM)], [0])})
    results = Evaluator(pipeline).run(cases)
    summary, by_scenario = summarize(results, EvalDataset(cases=cases), [])
    report = EvalReport(
        run_name="stored", started_at=results[0].created_at, dataset_sha256="abc", params={},
        results=results, summary=summary, by_scenario=by_scenario,
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id = log_report(report, uri, "test", tmp_path / "artifacts", DATASET)
    loaded_id, loaded = load_report("stored", uri, "test")
    assert loaded_id == run_id and loaded.summary == report.summary


def test_rescore_keeps_failed_cases():
    from src.evaluation.rescore import rescore
    dataset = EvalDataset(cases=[case("lost", question="Which optimizer?")])
    results = Evaluator(ScriptedPipeline({"Which optimizer?": RuntimeError("offline")})).run(dataset.cases)
    report = EvalReport(run_name="test", started_at=results[0].created_at, dataset_sha256="old",
                        params={}, results=results)
    fresh = rescore(report, dataset, "new")
    assert fresh.summary["error_rate"] == 1
    assert fresh.results[0].errors
    changed = EvalDataset(cases=[case("lost", question="Which model?")])
    with pytest.raises(ValueError, match="Question changed"):
        rescore(report, changed, "new")
