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
    """LEARN.md step 1: implement me.

    Create the collection, upsert points with the chunk text in the payload, and
    search with `client.search(...)`. Then flip `get_store()` to return this.
    """

    def __init__(self) -> None:
        raise NotImplementedError(
            "QdrantStore is your first learning task, see LEARN.md step 1. "
            "Use qdrant-client against settings.qdrant_url."
        )


def get_store() -> VectorStore:
    return InMemoryStore()
