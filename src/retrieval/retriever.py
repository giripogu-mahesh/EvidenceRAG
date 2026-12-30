"""Dense + BM25 -> RRF -> cross-encoder -> threshold."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings
from src.ingestion.pipeline import load_chunks
from src.retrieval.bm25 import BM25Index
from src.retrieval.context import build_paper_context
from src.retrieval.embedder import Embedder, SentenceTransformerEmbedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.index import check_index
from src.retrieval.query_rewrite import QueryRewriter
from src.retrieval.reranker import CrossEncoderReranker, Reranker
from src.retrieval.text import passage_text
from src.retrieval.vector_store import QdrantVectorStore
from src.schemas import AbstentionReason, Chunk, RetrievalResult, RetrievedPassage


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_top_k: int = 5
    min_rerank_score: float = 0.3
    use_paper_context: bool = True
    extra_candidates_per_query: int = 10


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        store: QdrantVectorStore,
        embedder: Embedder,
        reranker: Reranker,
        config: RetrievalConfig | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()
        self.rewriter = rewriter
        self.bm25 = BM25Index(chunks)
        self.paper_context = build_paper_context(chunks) if self.config.use_paper_context else {}

    def _candidates(self, queries: list[str]) -> list[RetrievedPassage]:
        """Search with every query and fuse all the rankings. Scores shown are the question's."""
        cfg = self.config
        rankings: list[list[str]] = []
        dense_info: dict[str, tuple[int, float]] = {}
        sparse_info: dict[str, tuple[int, float]] = {}
        for index, query in enumerate(queries):
            dense = self.store.search(self.embedder.embed_query(query), cfg.dense_top_k)
            sparse = self.bm25.search(query, cfg.sparse_top_k)
            rankings += [[cid for cid, _ in dense], [cid for cid, _ in sparse]]
            if index == 0:
                dense_info = {cid: (rank, score) for rank, (cid, score) in enumerate(dense, 1)}
                sparse_info = {cid: (rank, score) for rank, (cid, score) in enumerate(sparse, 1)}
        fused = reciprocal_rank_fusion(rankings, cfg.rrf_k)
        limit = cfg.rerank_candidates + cfg.extra_candidates_per_query * (len(queries) - 1)

        passages = []
        for chunk_id, rrf_score in fused[:limit]:
            dense_rank, dense_score = dense_info.get(chunk_id, (None, None))
            sparse_rank, sparse_score = sparse_info.get(chunk_id, (None, None))
            passages.append(
                RetrievedPassage(
                    chunk=self.chunks[chunk_id],
                    dense_rank=dense_rank,
                    dense_score=dense_score,
                    sparse_rank=sparse_rank,
                    sparse_score=sparse_score,
                    rrf_score=rrf_score,
                )
            )
        return passages

    def _rerank(self, queries: list[str], candidates: list[RetrievedPassage]) -> list[RetrievedPassage]:
        """Score every passage against every query, with and without paper context.

        A passage clears the threshold on its best score. Order fuses all the rankings, so one
        generous score cannot outrank a passage that is consistently relevant.
        """
        plain_texts = [passage_text(p.chunk) for p in candidates]
        context_texts = [passage_text(p.chunk, self.paper_context.get(p.chunk.paper_id)) for p in candidates]
        score_lists = []
        for query in queries:
            score_lists.append(self.reranker.score(query, plain_texts))
            if self.paper_context:
                score_lists.append(self.reranker.score(query, context_texts))

        by_id = {p.chunk.chunk_id: p for p in candidates}
        rankings = []
        for scores in score_lists:
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], -candidates[i].rrf_score))
            rankings.append([candidates[i].chunk.chunk_id for i in order])
        for index, passage in enumerate(candidates):
            passage.rerank_score = max(scores[index] for scores in score_lists)
        return [by_id[chunk_id] for chunk_id, _ in reciprocal_rank_fusion(rankings, self.config.rrf_k)]

    def retrieve(self, query: str) -> RetrievalResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        queries = [query] + (self.rewriter.rewrite(query) if self.rewriter else [])
        candidates = self._candidates(queries)
        if not candidates:
            return RetrievalResult(query=query, abstention_reason=AbstentionReason.NO_RESULTS)
        candidates = self._rerank(queries, candidates)

        cfg = self.config
        accepted = [p for p in candidates if (p.rerank_score or 0.0) >= cfg.min_rerank_score]
        accepted = accepted[: cfg.final_top_k]
        for rank, passage in enumerate(accepted, 1):
            passage.final_rank = rank
        rejected = [p for p in candidates if (p.rerank_score or 0.0) < cfg.min_rerank_score]
        return RetrievalResult(
            query=query,
            passages=accepted,
            rejected=rejected,
            abstention_reason=None if accepted else AbstentionReason.LOW_RERANK_SCORE,
        )

    def close(self) -> None:
        self.store.close()


def load_retriever(settings: Settings, rewriter: QueryRewriter | None = None, *,
                   embedder: Embedder | None = None, reranker: Reranker | None = None) -> HybridRetriever:
    """Construct the production retriever. Raises IndexStaleError if the index is out of date."""
    chunks_path = settings.processed_dir / "chunks.jsonl"
    check_index(chunks_path, settings.index_meta_path, settings.embedding_model)
    embedder = embedder or SentenceTransformerEmbedder(
        settings.embedding_model, settings.query_instruction, settings.embedding_batch_size
    )
    reranker = reranker or CrossEncoderReranker(settings.reranker_model)
    config = RetrievalConfig(
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rrf_k=settings.rrf_k,
        rerank_candidates=settings.rerank_candidates,
        final_top_k=settings.final_top_k,
        min_rerank_score=settings.min_rerank_score,
        use_paper_context=settings.rerank_paper_context,
    )
    store = QdrantVectorStore(settings.qdrant_path, settings.qdrant_collection)
    try:
        chunks = load_chunks(chunks_path)
        if not chunks or store.count() != len(chunks):
            from src.retrieval.index import IndexStaleError
            raise IndexStaleError("Incomplete collection. Run python -m scripts.build_index")
        return HybridRetriever(chunks, store, embedder, reranker, config, rewriter)
    except Exception:
        store.close()
        raise
