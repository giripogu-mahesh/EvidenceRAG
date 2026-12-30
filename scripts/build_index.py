"""Embed data/processed/chunks.jsonl into Qdrant: python -m scripts.build_index"""

from __future__ import annotations

import logging
import sys

from src.config import Settings
from src.logging_config import configure_logging
from src.retrieval.embedder import SentenceTransformerEmbedder
from src.retrieval.index import build_index
from src.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger("build_index")


def main() -> int:
    configure_logging()
    settings = Settings()
    try:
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
    logger.info("indexed %d chunks into %s", count, settings.qdrant_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
