"""Engine dispatcher: routes ingest/query to the configured RAG engine.

RAG_ENGINE=llamaindex -> llama_engine (default)
RAG_ENGINE=simple     -> core (hand-rolled, useful to compare against)

Entry points (CLI, MCP, API) import from here so switching engines is one env var.
"""
from __future__ import annotations

from .config import settings


def _impl():
    if settings.rag_engine == "simple":
        from . import core

        return core
    from . import llama_engine

    return llama_engine


def ingest_document(path: str) -> dict:
    return _impl().ingest_document(path)


def answer_query(question: str, top_k: int = 5) -> dict:
    return _impl().answer_query(question, top_k=top_k)
