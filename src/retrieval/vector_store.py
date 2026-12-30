"""Qdrant in local (embedded) mode. Only one process can open a storage folder at a time."""

from __future__ import annotations

import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.schemas import Chunk

BATCH = 256


class QdrantVectorStore:
    def __init__(self, path: Path, collection: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(path))
        self.collection = collection

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Replace the collection, so removed papers cannot linger in the index."""
        if not chunks or len(chunks) != len(vectors):
            raise ValueError("need one vector per chunk and at least one chunk")
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=vector,
                payload={"chunk_id": chunk.chunk_id, "paper_id": chunk.paper_id},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), BATCH):
            self.client.upsert(self.collection, points=points[start : start + BATCH])

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        response = self.client.query_points(self.collection, query=vector, limit=limit)
        return [(point.payload["chunk_id"], point.score) for point in response.points if point.payload]

    def close(self) -> None:
        self.client.close()
