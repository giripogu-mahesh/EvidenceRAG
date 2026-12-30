"""Dense embeddings."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """BGE embeddings. The instruction is added to queries only, never to passages."""

    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.query_instruction = query_instruction
        self.batch_size = batch_size

    def _encode(self, texts: list[str], progress: bool) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=progress,
        )
        return [vector.tolist() for vector in vectors]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, progress=True)

    def embed_query(self, query: str) -> list[float]:
        return self._encode([self.query_instruction + query], progress=False)[0]
