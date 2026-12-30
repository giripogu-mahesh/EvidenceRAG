"""Create and index the synthetic conflict corpus: python -m scripts.build_synthetic_corpus"""

from __future__ import annotations

import logging
import sys

from src.config import Settings
from src.evaluation.synthetic import write_corpus
from src.ingestion.chunker import Chunker, huggingface_token_counter
from src.ingestion.pipeline import ingest_directory
from src.logging_config import configure_logging
from src.retrieval.embedder import SentenceTransformerEmbedder
from src.retrieval.index import build_index
from src.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger("synthetic")


def main() -> int:
    configure_logging()
    settings = Settings().for_corpus("synthetic")
    try:
        paths = write_corpus(settings.pdf_dir)
        logger.info("wrote %d synthetic PDFs to %s", len(paths), settings.pdf_dir)
        chunker = Chunker(
            huggingface_token_counter(settings.embedding_model),
            settings.chunk_max_tokens,
            settings.chunk_overlap_tokens,
        )
        report = ingest_directory(settings.pdf_dir, settings.processed_dir, chunker)
        if report.failed:
            logger.error("ingestion failed for %s", [p.file_name for p in report.failed])
            return 1
        embedder = SentenceTransformerEmbedder(
            settings.embedding_model, settings.query_instruction, settings.embedding_batch_size
        )
        store = QdrantVectorStore(settings.qdrant_path, settings.qdrant_collection)
        try:
            count = build_index(
                settings.processed_dir / "chunks.jsonl",
                embedder,
                store,
                settings.index_meta_path,
                settings.embedding_model,
            )
        finally:
            store.close()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    logger.info("indexed %d synthetic chunks", count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
