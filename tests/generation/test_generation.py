from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.generation.citation_verifier import locate_quote
from src.generation.llm_client import GenerationError
from src.generation.pipeline import RAGPipeline
from src.ingestion.pdf_parser import _line_text, parse_pdf
from src.schemas import AbstentionReason, Chunk, RetrievalResult, RetrievedPassage

ADAM = "We used the Adam optimizer with warmup_steps = 4000 during training."
SGD = "We found that the Adam optimizer performs worse than SGD on this task."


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


class FakeRetriever:
    def __init__(self, passages: list[RetrievedPassage]) -> None:
        self.passages = passages

    def retrieve(self, query: str) -> RetrievalResult:
        reason = None if self.passages else AbstentionReason.LOW_RERANK_SCORE
        return RetrievalResult(query=query, passages=self.passages, abstention_reason=reason)


class FakeLLM:
    model_name = "fake"

    def __init__(self, *outputs: Any) -> None:
        self.outputs = [o if isinstance(o, str) else json.dumps(o) for o in outputs]
        self.calls = 0

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.calls += 1
        return self.outputs[min(self.calls, len(self.outputs)) - 1]


def claim(text: str, quote: str, source: str = "E1") -> dict[str, Any]:
    return {"evidence": [{"source_id": source, "quote": quote}], "text": text}


def output(*claims: Any, conflicts: list[Any] | None = None, insufficient: bool = False) -> dict[str, Any]:
    return {"insufficient_evidence": insufficient, "claims": list(claims), "conflicts": conflicts or []}


def ask(passages: list[RetrievedPassage], llm: FakeLLM):
    return RAGPipeline(FakeRetriever(passages), llm).answer("Which optimizer?")


def test_answer_is_cited_with_title_and_page() -> None:
    llm = FakeLLM(output(claim("Adam was used [E1].", "we used the   ADAM optimizer")))
    response = ask([passage("A", 7, ADAM)], llm)
    assert response.answer == "Adam was used [Paper A, p. 7]."
    assert response.citations[0].snippet == "We used the Adam optimizer"


def test_low_scores_abstain_without_calling_the_model() -> None:
    llm = FakeLLM(output())
    response = ask([], llm)
    assert response.abstention_reason is AbstentionReason.LOW_RERANK_SCORE
    assert llm.calls == 0


def test_system_prompt_describes_the_json_schema() -> None:
    from src.generation.prompts import system_prompt
    from src.schemas import LLMAnswer

    text = system_prompt(LLMAnswer.model_json_schema())
    assert "insufficient_evidence" in text and "source_id" in text


def test_decision_comes_after_the_claims() -> None:
    from src.schemas import LLMAnswer

    assert list(LLMAnswer.model_json_schema()["properties"])[-1] == "insufficient_evidence"


def test_late_decline_overrides_claims() -> None:
    draft = output(claim("Adam was used.", "We used the Adam optimizer"), insufficient=True)
    response = ask([passage("A", 1, ADAM)], FakeLLM(draft))
    assert response.abstention_reason is AbstentionReason.MODEL_DECLINED


def test_model_can_decline() -> None:
    response = ask([passage("A", 1, ADAM)], FakeLLM(output(insufficient=True)))
    assert response.abstention_reason is AbstentionReason.MODEL_DECLINED


@pytest.mark.parametrize(
    "bad",
    [
        claim("Adam was used.", "the authors chose the Adam method"),  # invented quote
        claim("Training used 8000 warmup steps.", "warmup_steps = 4000 during"),  # wrong number
    ],
)
def test_unverifiable_claims_retry_then_abstain(bad: dict[str, Any]) -> None:
    llm = FakeLLM(output(bad))
    response = ask([passage("A", 1, ADAM)], llm)
    assert response.abstention_reason is AbstentionReason.CITATION_CHECK_FAILED
    assert response.dropped_claims == 1
    assert llm.calls == 2


def test_numeric_claim_keeps_only_quotes_that_contain_its_numbers() -> None:
    table = "Model Transformer (big) 28.4 41.8 2.3 10^19 and other rows follow here"
    dev = "big 6 1024 4096 16 0.3 300K 4.33 26.4 213 with 28.4 mentioned only later in this chunk"
    draft = {
        "evidence": [
            {"source_id": "E1", "quote": "Transformer (big) 28.4 41.8"},
            {"source_id": "E2", "quote": "big 6 1024 4096 16 0.3 300K"},
        ],
        "text": "The big model scored 28.4 BLEU.",
    }
    response = ask([passage("A", 8, table), passage("A", 9, dev)], FakeLLM(output(draft)))
    assert [c.page_number for c in response.citations] == [8]

    only_in_chunk = claim("The big model scored 28.4 BLEU.", "big 6 1024 4096 16 0.3 300K", "E1")
    dropped = ask([passage("A", 9, dev)], FakeLLM(output(only_in_chunk)))
    assert dropped.abstention_reason is AbstentionReason.CITATION_CHECK_FAILED


ABSTRACT = (
    "LoRA is evaluated on GPT-3 175B. "
    "LoRA can reduce the number of trainable parameters by 10,000 times."
)
QUOTE = "LoRA can reduce the number of trainable parameters by 10,000 times"


def test_digits_inside_names_are_checked_as_names() -> None:
    known = claim("LoRA reduces trainable parameters for GPT-3 175B by 10,000 times.", QUOTE)
    assert not ask([passage("A", 1, ABSTRACT)], FakeLLM(output(known))).insufficient_evidence

    # A name that appears only in the question is a restatement, not an invented fact.
    text = "On the validation split, a dropout rate of 0.1 cut perplexity by 4.2 percent."
    restated = claim(
        "On WikiText-2, dropout of 0.1 cut perplexity by 4.2 percent.",
        "dropout rate of 0.1 cut perplexity by 4.2 percent",
    )
    pipeline = RAGPipeline(FakeRetriever([passage("A", 1, text)]), FakeLLM(output(restated)))
    assert not pipeline.answer("Does dropout help on WikiText-2?").insufficient_evidence

    invented = claim("LoRA reduces trainable parameters for GPT-4 by 10,000 times.", QUOTE)
    dropped = ask([passage("A", 1, ABSTRACT)], FakeLLM(output(invented)))
    assert dropped.abstention_reason is AbstentionReason.CITATION_CHECK_FAILED


def test_conflict_needs_two_papers() -> None:
    a = claim("Paper A used Adam.", "We used the Adam optimizer", "E1")
    b = claim("Paper B found Adam worse than SGD.", "Adam optimizer performs worse than SGD", "E2")
    llm = FakeLLM(output(conflicts=[{"topic": "Adam", "positions": [a, b]}]))
    response = ask([passage("A", 1, ADAM), passage("B", 2, SGD)], llm)
    assert len(response.conflicts) == 1
    assert "[Paper A, p. 1]" in response.answer and "[Paper B, p. 2]" in response.answer

    same_paper = ask([passage("A", 1, ADAM), passage("A", 2, SGD)], llm)
    assert not same_paper.conflicts and len(same_paper.claims) == 2


def test_invalid_json_is_an_error_not_an_abstention() -> None:
    with pytest.raises(GenerationError):
        ask([passage("A", 1, ADAM)], FakeLLM("not json"))


def test_quote_matching_tolerates_punctuation_only() -> None:
    text = "The model’s score – 41.4 – was high."
    assert locate_quote("The model's score - 41.4", text) == "The model’s score – 41.4"
    assert locate_quote("The model's score - 47.4", text) is None


def span(text: str, size: float, flags: int = 0) -> dict[str, Any]:
    return {"text": text, "size": size, "flags": flags}


@pytest.mark.parametrize(
    ("before", "raised", "expected"),
    [
        ("ε = 10", "−9", "ε = 10^-9"),
        ("rate d", "−0.5", "rate d^-0.5"),
        ("2 × 10", "5", "2 × 10^5"),
        ("Attention works", "2", "Attention works2"),  # footnote marker
    ],
)
def test_exponents(before: str, raised: str, expected: str) -> None:
    assert _line_text([span(before, 10), span(raised, 7, flags=1)]) == expected


def test_parser_still_reads_a_plain_pdf(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    for row in range(8):
        page.insert_text((72, 100 + 14 * row), "A plain line of body text in the paper.", fontsize=10)
    doc.save(tmp_path / "a.pdf")
    assert parse_pdf(tmp_path / "a.pdf").pages[0].blocks


def test_claim_checker_drops_unsupported_and_irrelevant_claims() -> None:
    from src.generation.claim_checker import ClaimChecker

    first = claim("Adam was used.", "We used the Adam optimizer with warmup_steps = 4000")
    second = claim("Training used warmup.", "warmup_steps = 4000 during training")
    verdicts = [{"supported": True, "relevant": True}, {"supported": True, "relevant": False}]
    llm = FakeLLM(output(first, second), *verdicts)
    # FakeLLM replays outputs in order: one answer, then one verdict per claim.
    pipeline = RAGPipeline(FakeRetriever([passage("A", 1, ADAM)]), llm, ClaimChecker(llm))
    response = pipeline.answer("Which optimizer?")
    assert [c.text for c in response.claims] == ["Adam was used."]
    assert response.dropped_claims == 1


def test_claim_checker_treats_an_unreadable_verdict_as_unsupported() -> None:
    from src.generation.claim_checker import ClaimChecker

    only = claim("Adam was used.", "We used the Adam optimizer with warmup_steps = 4000")
    llm = FakeLLM(output(only), "garbage")
    pipeline = RAGPipeline(FakeRetriever([passage("A", 1, ADAM)]), llm, ClaimChecker(llm))
    response = pipeline.answer("Which optimizer?")
    assert response.abstention_reason is AbstentionReason.CITATION_CHECK_FAILED


def test_ollama_think_is_sent_only_when_configured() -> None:
    from src.generation.llm_client import OllamaClient
    from tests.evaluation.fake_ollama import fake_ollama

    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    with fake_ollama() as (host, requests):
        OllamaClient(host, "m", 8192, 0.0, 100).generate("s", "u", schema)
        OllamaClient(host, "m", 8192, 0.0, 100, think=False).generate("s", "u", schema)
    assert "think" not in requests[0]
    assert requests[1]["think"] is False
