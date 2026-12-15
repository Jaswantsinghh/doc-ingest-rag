"""LlamaIndex-based engine (LEARN.md step 2).

Same job as core.py, but the chunking, embedding, storage, retrieval and answer
synthesis are handled by LlamaIndex instead of hand-rolled. Qdrant stays as the
vector store, so this builds directly on step 1.

Two idiomatic pieces:
  - IngestionPipeline: documents -> transformations (split + embed) -> vector store.
  - VectorStoreIndex.from_vector_store + a query engine: retrieve -> synthesise.

The models default to the configured OpenAI-compatible endpoint, but every entry
point accepts overrides so tests can inject MockEmbedding / MockLLM and run with
no network.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .config import settings
from .core import load_text  # reuse the PDF / text loader from step 0


def _default_vector_store():
    from llama_index.vector_stores.qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient

    client = (
        QdrantClient(path=settings.qdrant_path)
        if settings.qdrant_path
        else QdrantClient(url=settings.qdrant_url)
    )
    return QdrantVectorStore(client=client, collection_name=settings.qdrant_collection)


def _default_embed():
    from llama_index.embeddings.openai import OpenAIEmbedding

    return OpenAIEmbedding(
        model=settings.embed_model,
        api_key=settings.openai_api_key,
        api_base=settings.openai_base_url,
    )


def _default_llm():
    from llama_index.llms.openai import OpenAI

    return OpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        api_base=settings.openai_base_url,
    )


def ingest_document(path: str, *, vector_store=None, embed_model=None) -> dict:
    from llama_index.core import Document
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.node_parser import SentenceSplitter

    text = load_text(path)
    if not text.strip():
        return {"path": path, "chunks": 0, "note": "no extractable text (scanned PDF?)"}

    doc_id = hashlib.sha1(path.encode()).hexdigest()[:12]
    document = Document(text=text, metadata={"source": Path(path).name, "doc_id": doc_id})

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap),
            embed_model or _default_embed(),
        ],
        vector_store=vector_store or _default_vector_store(),
    )
    nodes = pipeline.run(documents=[document])
    return {"path": path, "doc_id": doc_id, "chunks": len(nodes), "engine": "llamaindex"}


def answer_query(question: str, top_k: int = 5, *, vector_store=None, embed_model=None, llm=None) -> dict:
    from llama_index.core import VectorStoreIndex

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store or _default_vector_store(),
        embed_model=embed_model or _default_embed(),
    )
    engine = index.as_query_engine(similarity_top_k=top_k, llm=llm or _default_llm())
    response = engine.query(question)

    sources = [
        {"source": n.metadata.get("source", ""), "score": round(float(n.score or 0.0), 3)}
        for n in response.source_nodes
    ]
    return {"answer": str(response), "sources": sources, "engine": "llamaindex"}
