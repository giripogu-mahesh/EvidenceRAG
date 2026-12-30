"""Build the dense index and detect when it no longer matches the chunks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.ingestion.pipeline import load_chunks
from src.retrieval.embedder import Embedder
from src.retrieval.text import passage_text
from src.retrieval.vector_store import QdrantVectorStore


class IndexStaleError(RuntimeError):
    """The index is missing or was built from different chunks or another model."""


def _fingerprint(chunks_path: Path, embedding_model: str) -> dict[str, str]:
    return {
        "chunks_sha256": hashlib.sha256(chunks_path.read_bytes()).hexdigest(),
        "embedding_model": embedding_model,
    }


def build_index(
    chunks_path: Path,
    embedder: Embedder,
    store: QdrantVectorStore,
    meta_path: Path,
    embedding_model: str,
) -> int:
    chunks = load_chunks(chunks_path)
    if not chunks:
        raise ValueError(f"no chunks in {chunks_path}; run ingestion first")
    meta_path.unlink(missing_ok=True)  # a half-built index must not look valid
    vectors = embedder.embed_passages([passage_text(c) for c in chunks])
    store.rebuild(chunks, vectors)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(_fingerprint(chunks_path, embedding_model)), encoding="utf-8")
    return len(chunks)


def check_index(chunks_path: Path, meta_path: Path, embedding_model: str) -> None:
    if not chunks_path.exists() or not meta_path.exists():
        raise IndexStaleError("no index found; run: python -m scripts.build_index")
    if json.loads(meta_path.read_text(encoding="utf-8")) != _fingerprint(chunks_path, embedding_model):
        raise IndexStaleError("chunks or model changed; run: python -m scripts.build_index")
