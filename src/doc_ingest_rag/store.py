"""Vector store abstraction.

The default is a dependency-free in-memory store so the project runs out of the
box. LEARN.md step 1 is to implement QdrantStore with the same interface and make
it the default, which is the whole point of the exercise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import settings


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    source: str
    embedding: list[float] = field(default_factory=list)


class VectorStore:
    def upsert(self, chunks: list[Chunk]) -> None: ...
    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[Chunk, float]]: ...


class InMemoryStore(VectorStore):
    """Cosine similarity over an in-process list. Persists to a JSON file so the
    CLI `ingest` and `query` commands can share state across runs."""

    def __init__(self, path: str = "data/store.json") -> None:
        self.path = Path(path)
        self.chunks: list[Chunk] = []
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.chunks = [Chunk(**c) for c in raw]

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([c.__dict__ for c in self.chunks]))

    def upsert(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._persist()

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        matrix = np.array([c.embedding for c in self.chunks], dtype=np.float32)
        q = np.array(query_embedding, dtype=np.float32)
        sims = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
        order = np.argsort(-sims)[:top_k]
        return [(self.chunks[i], float(sims[i])) for i in order]


class QdrantStore(VectorStore):
    """Qdrant-backed store (LEARN.md step 1).

    Concepts worth internalising here:
      - A *collection* is like a table for vectors. Every vector in it has the
        same dimension and distance metric (we use cosine).
      - A *point* is one row: an id, the vector, and a free-form *payload*
        (our chunk text + metadata). Payload is what lets you filter later
        ("only chunks from doc X"), which is a big reason to pick Qdrant.
      - Under the hood Qdrant indexes vectors with HNSW, a graph that makes
        nearest-neighbour search approximate but fast at scale.

    The same client API works embedded (local path / :memory:) or against a
    server, so dev, tests, and prod share one code path.
    """

    def __init__(self, client=None, collection: str | None = None) -> None:
        from qdrant_client import QdrantClient

        if client is not None:
            self.client = client
        elif settings.qdrant_path:
            # embedded mode: no server process needed
            self.client = QdrantClient(path=settings.qdrant_path)
        else:
            self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = collection or settings.qdrant_collection
        # Fail fast so get_store() can fall back if the server is unreachable.
        self.client.get_collections()

    def _ensure_collection(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        from qdrant_client.models import PointStruct

        self._ensure_collection(len(chunks[0].embedding))
        points = [
            PointStruct(
                id=c.id,  # a UUID string; Qdrant accepts UUIDs or unsigned ints
                vector=c.embedding,
                payload={"text": c.text, "doc_id": c.doc_id, "source": c.source},
            )
            for c in chunks
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.client.collection_exists(self.collection):
            return []
        hits = self.client.query_points(
            self.collection, query=query_embedding, limit=top_k, with_payload=True
        ).points
        results = []
        for p in hits:
            pl = p.payload or {}
            chunk = Chunk(
                id=str(p.id),
                text=pl.get("text", ""),
                doc_id=pl.get("doc_id", ""),
                source=pl.get("source", ""),
            )
            results.append((chunk, float(p.score)))
        return results


def get_store() -> VectorStore:
    if settings.store_backend == "qdrant":
        try:
            return QdrantStore()
        except Exception as exc:  # server down / client missing
            print(f"[store] Qdrant unavailable ({exc}); using in-memory store.")
            return InMemoryStore()
    return InMemoryStore()
