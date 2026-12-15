"""QdrantStore round-trip, using Qdrant embedded (:memory:) so no server is needed."""
import uuid

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient

from doc_ingest_rag.store import Chunk, QdrantStore


def _chunk(text, vec):
    return Chunk(id=str(uuid.uuid4()), text=text, doc_id="d1", source="a.txt", embedding=vec)


def test_qdrant_upsert_and_search_returns_nearest():
    store = QdrantStore(client=QdrantClient(":memory:"), collection="test")
    store.upsert(
        [
            _chunk("cats are mammals", [1.0, 0.0, 0.0]),
            _chunk("the sky is blue", [0.0, 1.0, 0.0]),
            _chunk("dogs are mammals", [0.9, 0.1, 0.0]),
        ]
    )
    results = store.search([1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    # closest vector to [1,0,0] is the cats chunk, with a near-1.0 cosine score
    top_chunk, top_score = results[0]
    assert top_chunk.text == "cats are mammals"
    assert top_score > 0.99
    # payload round-trips
    assert top_chunk.source == "a.txt"


def test_search_empty_collection_returns_nothing():
    store = QdrantStore(client=QdrantClient(":memory:"), collection="empty")
    assert store.search([1.0, 0.0, 0.0]) == []
