"""Compare BM25, dense retrieval and optionally the reranked pipeline without calling an LLM."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.config import Settings
from src.evaluation.dataset import chunk_matches, load_dataset, unmatched_groups
from src.ingestion.pipeline import load_chunks
from src.retrieval.bm25 import BM25Index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/eval/runs/retrieval.json"))
    args = parser.parse_args()
    cfg = Settings()
    dataset = load_dataset(cfg.eval_dataset_path)
    k = cfg.final_top_k
    results = {}
    for corpus in ("real", "synthetic"):
        settings = cfg.for_corpus(corpus)
        path = settings.processed_dir / "chunks.jsonl"
        chunks = load_chunks(path)
        cases = [c for c in dataset.cases if c.corpus == corpus and c.evidence]
        missing = unmatched_groups(cases, chunks)
        if missing:
            raise ValueError(missing)
        lookup = {c.chunk_id: c for c in chunks}
        bm = BM25Index(chunks)
        store = None
        if args.hybrid:
            from src.retrieval.retriever import load_retriever
            retriever = load_retriever(settings)
            store, embedder = retriever.store, retriever.embedder
        elif args.dense:
            from src.retrieval.embedder import SentenceTransformerEmbedder
            from src.retrieval.index import check_index
            from src.retrieval.vector_store import QdrantVectorStore
            check_index(path, settings.index_meta_path, settings.embedding_model)
            embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.query_instruction)
            store = QdrantVectorStore(settings.qdrant_path, settings.qdrant_collection)
        try:
            for case in cases:
                for mode in ["bm25"] + (["dense"] if store else []) + (["hybrid"] if args.hybrid else []):
                    start = perf_counter()
                    if mode == "hybrid":
                        ranked = [p.chunk for p in retriever.retrieve(case.question).passages]
                    else:
                        hits = (bm.search(case.question, k) if mode == "bm25"
                                else store.search(embedder.embed_query(case.question), k))
                        ranked = [lookup[cid] for cid, _ in hits]
                    ms = (perf_counter() - start) * 1000
                    ranks = [next((i for i, c in enumerate(ranked, 1) if chunk_matches(c, group)), None)
                             for group in case.evidence]
                    found = [r for r in ranks if r]
                    results.setdefault(mode, []).append(dict(
                        case=case.id, group_ranks=ranks, recall=len(found) / len(ranks),
                        reciprocal_rank=1 / min(found) if found else 0, ms=round(ms, 2)))
                print(case.id, flush=True)
        finally:
            if store:
                store.close()
    summary = {mode: {key: mean(row[key] for row in rows)
                      for key in ("recall", "reciprocal_rank", "ms")} for mode, rows in results.items()}
    print(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(k=k, summary=summary, results=results), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
