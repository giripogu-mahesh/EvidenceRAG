from __future__ import annotations

import json
import zlib
from pathlib import Path

import pytest

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.context import build_paper_context
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.index import IndexStaleError, build_index, check_index
from src.retrieval.retriever import HybridRetriever, RetrievalConfig
from src.retrieval.vector_store import QdrantVectorStore
from src.schemas import AbstentionReason, Chunk


def chunk(number: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"c{number}",
        paper_id="p",
        paper_title="Paper",
        file_name="p.pdf",
        page_number=number,
        chunk_index=number,
        text=text,
        token_count=len(text.split()),
    )


CHUNKS = [
    chunk(1, "LoRA freezes pretrained weights and trains low-rank matrices."),
    chunk(2, "The Transformer relies on multi-head self-attention."),
    chunk(3, "Dropout and label smoothing regularize training."),
]


class FakeEmbedder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    def embed_query(self, query: str) -> list[float]:
        vector = [0.0] * 64
        for token in tokenize(query):
            vector[zlib.crc32(token.encode()) % 64] += 1.0
        vector[0] += 0.01  # never a zero vector
        return vector

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class FakeReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        wanted = set(tokenize(query))
        return [len(wanted & set(tokenize(p))) / len(wanted) for p in passages]


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_matches_compound_parts_only_when_shared() -> None:
    index = BM25Index(CHUNKS)
    assert index.search("low rank adaptation", 5)[0][0] == "c1"
    assert index.search("photosynthesis", 5) == []


def test_index_retrieve_and_abstain(tmp_path: Path) -> None:
    chunks_path, meta = tmp_path / "chunks.jsonl", tmp_path / "index_meta.json"
    chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in CHUNKS), encoding="utf-8")
    store = QdrantVectorStore(tmp_path / "qdrant", "test")
    try:
        with pytest.raises(IndexStaleError):
            check_index(chunks_path, meta, "fake")
        assert build_index(chunks_path, FakeEmbedder(), store, meta, "fake") == 3
        assert build_index(chunks_path, FakeEmbedder(), store, meta, "fake") == 3  # no duplicates
        assert store.count() == 3
        check_index(chunks_path, meta, "fake")

        retriever = HybridRetriever(
            CHUNKS, store, FakeEmbedder(), FakeReranker(), RetrievalConfig(min_rerank_score=0.5)
        )
        found = retriever.retrieve("How does multi-head self-attention work?")
        assert found.passages[0].chunk.chunk_id == "c2"
        assert found.passages[0].final_rank == 1
        assert all((p.rerank_score or 0) >= 0.5 for p in found.passages)
        assert all((p.rerank_score or 0) < 0.5 for p in found.rejected)

        missing = retriever.retrieve("quantum chromodynamics lattice results")
        assert missing.abstention_reason is AbstentionReason.LOW_RERANK_SCORE
        assert not missing.passages

        chunks_path.write_text(CHUNKS[0].model_dump_json() + "\n", encoding="utf-8")
        with pytest.raises(IndexStaleError):
            check_index(chunks_path, meta, "fake")
    finally:
        store.close()


def test_paper_context_rescues_chunk_that_omits_method_name(tmp_path: Path) -> None:
    first = chunk(1, "Old models are slow. We propose the Transformer.")
    abstract = first.model_copy(update={"section": "Abstract"})
    optimizer = chunk(2, "We used the Adam optimizer.")
    chunks = [abstract, optimizer]
    assert build_paper_context(chunks) == {"p": "We propose the Transformer."}

    store = QdrantVectorStore(tmp_path / "qdrant", "test")
    try:
        store.rebuild(chunks, FakeEmbedder().embed_passages([c.text for c in chunks]))
        for use_context, expected in [(False, False), (True, True)]:
            config = RetrievalConfig(min_rerank_score=0.9, use_paper_context=use_context)
            retriever = HybridRetriever(chunks, store, FakeEmbedder(), FakeReranker(), config)
            found = retriever.retrieve("Transformer optimizer")
            assert ("c2" in [p.chunk.chunk_id for p in found.passages]) is expected
    finally:
        store.close()


class FixedRewriter:
    def __init__(self, queries: list[str]) -> None:
        self.queries = queries

    def rewrite(self, question: str) -> list[str]:
        return self.queries


def test_rewritten_queries_find_evidence_the_question_words_miss(tmp_path: Path) -> None:
    chunks = [chunk(1, "We used the Adam optimizer for all of our runs."), chunk(2, "Dropout was applied.")]
    store = QdrantVectorStore(tmp_path / "qdrant", "test")
    try:
        store.rebuild(chunks, FakeEmbedder().embed_passages([c.text for c in chunks]))
        question = "Which gradient-based learning algorithm did they rely on?"
        config = RetrievalConfig(min_rerank_score=0.5)

        plain = HybridRetriever(chunks, store, FakeEmbedder(), FakeReranker(), config)
        assert plain.retrieve(question).abstention_reason is AbstentionReason.LOW_RERANK_SCORE

        rewriter = FixedRewriter(["Adam optimizer used"])
        rewritten = HybridRetriever(chunks, store, FakeEmbedder(), FakeReranker(), config, rewriter)
        found = rewritten.retrieve(question)
        assert [p.chunk.chunk_id for p in found.passages] == ["c1"]
    finally:
        store.close()


def test_query_rewriter_cleans_and_survives_failures() -> None:
    from src.generation.llm_client import GenerationError
    from src.retrieval.query_rewrite import LLMQueryRewriter

    class FakeLLM:
        model_name = "fake"

        def __init__(self, reply: str | Exception) -> None:
            self.reply = reply

        def generate(self, system: str, user: str, schema: dict) -> str:  # type: ignore[type-arg]
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

    names = ["Adam optimizer", "adam optimizer", "ab", "which optimizer?", "q1 text", "q2 text"]
    expected = ["Adam optimizer", "q1 text", "q2 text"]
    assert LLMQueryRewriter(FakeLLM(json.dumps({"queries": names}))).rewrite("Which optimizer?") == expected
    assert LLMQueryRewriter(FakeLLM("not json")).rewrite("Which optimizer?") == []
    assert LLMQueryRewriter(FakeLLM(GenerationError("down"))).rewrite("Which optimizer?") == []
