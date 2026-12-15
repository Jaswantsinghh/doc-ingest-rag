"""Ingestion + retrieval core. Provider-agnostic via the OpenAI-compatible API."""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

from .config import settings
from .store import Chunk, get_store

_client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)


def load_text(path: str) -> str:
    """Extract text from a PDF or plain-text file. This is the 'messy data' edge:
    scanned PDFs return little text and are the reason OCR exists (a future worker)."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        reader = PdfReader(str(p))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return p.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    words = text.split()
    if not words:
        return []
    chunks, step = [], max(1, size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = _client.embeddings.create(model=settings.embed_model, input=texts)
    return [d.embedding for d in resp.data]


def ingest_document(path: str) -> dict:
    """Load -> chunk -> embed -> store. Returns a small ingestion report."""
    text = load_text(path)
    pieces = chunk_text(text)
    if not pieces:
        return {"path": path, "chunks": 0, "note": "no extractable text (scanned PDF?)"}

    doc_id = hashlib.sha1(path.encode()).hexdigest()[:12]
    vectors = embed(pieces)
    chunks = [
        Chunk(id=str(uuid.uuid4()), text=t, doc_id=doc_id, source=Path(path).name, embedding=v)
        for t, v in zip(pieces, vectors)
    ]
    get_store().upsert(chunks)
    return {"path": path, "doc_id": doc_id, "chunks": len(chunks)}


def answer_query(question: str, top_k: int = 5) -> dict:
    """Retrieve -> ground -> answer with citations."""
    q_vec = embed([question])[0]
    hits = get_store().search(q_vec, top_k=top_k)
    if not hits:
        return {"answer": "No documents ingested yet.", "sources": []}

    context = "\n\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits))
    prompt = (
        "Answer the question using only the context. Cite sources as [n]. "
        "If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = _client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return {
        "answer": resp.choices[0].message.content,
        "sources": [{"source": c.source, "score": round(s, 3)} for c, s in hits],
    }
