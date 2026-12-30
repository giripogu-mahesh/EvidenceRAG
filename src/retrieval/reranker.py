"""Cross-encoder reranking: reads query and passage together."""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score in [0, 1] per passage."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 16, max_length: int = 512) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        # Set the activation explicitly so the sigmoid is applied exactly once.
        self.model = CrossEncoder(model_name, max_length=max_length, activation_fn=torch.nn.Sigmoid())
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, passage) for passage in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]
