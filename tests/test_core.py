"""Unit tests that don't require network or an API key."""
from doc_ingest_rag.core import chunk_text


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(2000))
    chunks = chunk_text(text, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 100 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
