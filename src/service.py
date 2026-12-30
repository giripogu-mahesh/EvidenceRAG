"""Single-user runtime. A failed upload leaves the active corpus untouched."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter

from src.config import Settings
from src.evaluation.synthetic import write_corpus
from src.generation.llm_client import create_llm_client
from src.generation.pipeline import create_pipeline
from src.ingestion.chunker import Chunker, huggingface_token_counter, split_sentences
from src.ingestion.pipeline import ingest_directory, load_chunks
from src.retrieval.bm25 import BM25Index, tokenize
from src.schemas import (AbstentionReason, Citation, Claim, RAGResponse, RetrievalResult,
                         RetrievedPassage)


class Excerpts:
    """Literal source sentences for offline inspection. No generated conclusions."""
    def __init__(self, chunks, k):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.index = BM25Index(chunks)
        self.k = k

    def retrieve(self, query):
        hits = self.index.search(query, self.k)
        passages = [RetrievedPassage(chunk=self.chunks[cid], sparse_score=score,
                                     sparse_rank=i, rrf_score=0, final_rank=i)
                    for i, (cid, score) in enumerate(hits, 1)]
        return RetrievalResult(query=query, passages=passages,
                               abstention_reason=None if hits else AbstentionReason.NO_RESULTS)

    def answer(self, query):
        start = perf_counter()
        result = self.retrieve(query)
        terms = set(tokenize(query))
        best = {}
        for passage in result.passages:
            c = passage.chunk
            for sentence in split_sentences(c.text):
                matches = len(terms.intersection(tokenize(sentence)))
                if len(sentence) < 15 or matches < max(1, len(terms) * 0.4):
                    continue
                score = (matches, min(180, len(sentence)))
                if c.paper_id in best and best[c.paper_id][0] >= score:
                    continue
                citation = Citation(chunk_id=c.chunk_id, paper_id=c.paper_id, paper_title=c.paper_title,
                                    page_number=c.page_number, snippet=sentence)
                best[c.paper_id] = (score, Claim(text=sentence, citations=[citation]))
        claims = [claim for _, claim in sorted(best.values(), key=lambda pair: pair[0], reverse=True)][:3]
        return RAGResponse(question=query, passages=result.passages, claims=claims,
                           insufficient_evidence=not claims,
                           abstention_reason=None if claims else AbstentionReason.NO_RESULTS,
                           latency_ms=(perf_counter() - start) * 1000)


class Library:
    def __init__(self, mode, settings=None):
        self.cfg = settings or Settings()
        self.mode = mode
        self.lock = RLock()
        self.runtime = self.temp = self.reader = None
        self.origin = "empty"
        if mode == "demo":
            self.replace([], synthetic=True)
        elif mode == "full" and self.cfg.index_meta_path.exists():
            self._activate(self.cfg, None, "disk")
        elif mode not in ("full", "offline"):
            raise ValueError("Unknown mode")

    def _activate(self, cfg, temp, origin, model=None):
        if self.mode == "full":
            from src.retrieval.query_rewrite import LLMQueryRewriter
            from src.retrieval.retriever import load_retriever
            llm = self.runtime.llm if self.runtime else create_llm_client(cfg)
            reader = load_retriever(cfg, LLMQueryRewriter(llm) if cfg.query_rewrite else None,
                                    embedder=model, reranker=self.reader.reranker if self.reader else None)
            runtime = create_pipeline(cfg, reader, llm)
        else:
            reader = runtime = Excerpts(load_chunks(cfg.processed_dir / "chunks.jsonl"), cfg.final_top_k)
        self.close()
        self.reader, self.runtime, self.temp, self.origin = reader, runtime, temp, origin

    def replace(self, documents, synthetic=False):
        with self.lock:
            temp = TemporaryDirectory(prefix="evidencerag-")
            root = Path(temp.name)
            cfg = self.cfg.model_copy(update=dict(pdf_dir=root / "pdfs", processed_dir=root / "chunks",
                                                   qdrant_path=root / "index" / "qdrant"))
            try:
                cfg.pdf_dir.mkdir()
                if synthetic:
                    write_corpus(cfg.pdf_dir)
                else:
                    if not 1 <= len(documents) <= 100:
                        raise ValueError("Select 1 to 100 PDFs.")
                    for i, content in enumerate(documents):
                        if not content.startswith(b"%PDF-"):
                            raise ValueError(f"File {i+1} is not a PDF.")
                        (cfg.pdf_dir / f"paper-{i+1}.pdf").write_bytes(content)
                counter = (huggingface_token_counter(cfg.embedding_model) if self.mode == "full"
                           else lambda s: len(s.split()))
                report = ingest_directory(cfg.pdf_dir, cfg.processed_dir,
                                          Chunker(counter, cfg.chunk_max_tokens, cfg.chunk_overlap_tokens),
                                          cfg.include_references)
                if report.failed:
                    raise ValueError(f"{report.failed[0].file_name} failed. Check for scans or encryption.")
                model = None
                if self.mode == "full":
                    from src.retrieval.embedder import SentenceTransformerEmbedder
                    from src.retrieval.index import build_index
                    from src.retrieval.vector_store import QdrantVectorStore
                    model = (self.reader.embedder if self.reader else
                             SentenceTransformerEmbedder(cfg.embedding_model, cfg.query_instruction,
                                                         cfg.embedding_batch_size))
                    store = QdrantVectorStore(cfg.qdrant_path, cfg.qdrant_collection)
                    try:
                        build_index(cfg.processed_dir / "chunks.jsonl", model, store,
                                    cfg.index_meta_path, cfg.embedding_model)
                    finally:
                        store.close()
                self._activate(cfg, temp, "synthetic" if synthetic else "upload", model)
            except Exception:
                temp.cleanup()
                raise
            return self.status()

    def status(self):
        with self.lock:
            chunks = self.reader.chunks if self.reader else {}
            papers = {c.paper_id: c.paper_title for c in chunks.values()}
            return dict(mode=self.mode, origin=self.origin, papers=list(papers.values()),
                        chunks=len(chunks), ready=bool(chunks))

    def query(self, question, search=False):
        with self.lock:
            if self.runtime is None:
                raise RuntimeError("No corpus")
            return self.reader.retrieve(question) if search else self.runtime.answer(question)

    def close(self):
        with self.lock:
            if self.reader and self.mode == "full":
                self.reader.close()
            if self.temp:
                self.temp.cleanup()
            self.runtime = self.reader = self.temp = None
            self.origin = "empty"
