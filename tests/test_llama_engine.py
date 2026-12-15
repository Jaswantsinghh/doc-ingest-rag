"""LlamaIndex engine end-to-end, with Mock models + Qdrant :memory: (no network)."""
import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("qdrant_client")

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from doc_ingest_rag import llama_engine


def _store():
    return QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="t")


def test_ingest_then_query_runs_end_to_end(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text(
        "Qdrant stores vectors with payloads. LlamaIndex orchestrates ingestion and "
        "retrieval. The ingestion pipeline splits, embeds, and writes nodes."
    )
    store = _store()
    embed = MockEmbedding(embed_dim=32)

    report = llama_engine.ingest_document(str(doc), vector_store=store, embed_model=embed)
    assert report["engine"] == "llamaindex"
    assert report["chunks"] >= 1

    out = llama_engine.answer_query(
        "what does the ingestion pipeline do?",
        top_k=2,
        vector_store=store,
        embed_model=embed,
        llm=MockLLM(),
    )
    assert "answer" in out and isinstance(out["answer"], str)
    assert isinstance(out["sources"], list) and len(out["sources"]) >= 1


def test_empty_file_reports_zero_chunks(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   ")
    report = llama_engine.ingest_document(
        str(empty), vector_store=_store(), embed_model=MockEmbedding(embed_dim=32)
    )
    assert report["chunks"] == 0
