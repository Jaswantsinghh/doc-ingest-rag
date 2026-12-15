"""Composable retrievers that return best-first chunk ids for a query.

This is the seam between retrieval (hybrid.py) and measurement (eval.py). Each
builder returns a plain `retriever(query) -> list[str]` closure, so the same eval
harness can A/B a dense baseline against hybrid + cross-encoder re-rank on one
labelled set (LEARN.md step 3: "wire into the engines and measure hit-rate").

Embedding is injected (`embed_query`) rather than imported from core, so the whole
retrieval path is unit-testable with deterministic vectors and no network/model.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from .hybrid import cross_encoder_rerank, dense_ranking, hybrid_search
from .store import Chunk

EmbedQuery = Callable[[str], Sequence[float]]
Retriever = Callable[[str], list[str]]


def dense_retriever(chunks: list[Chunk], embed_query: EmbedQuery, top_k: int = 5) -> Retriever:
    """Dense-only (cosine) retriever. The baseline you measure everything against."""

    def retrieve(query: str) -> list[str]:
        order = dense_ranking(list(embed_query(query)), chunks)
        return [chunks[i].id for i in order[:top_k]]

    return retrieve


def hybrid_retriever(
    chunks: list[Chunk],
    embed_query: EmbedQuery,
    top_k: int = 5,
    rerank_scorer: Callable[[str, str], float] | None = None,
    fuse_depth: int = 20,
) -> Retriever:
    """Hybrid (dense + BM25, RRF-fused) with an optional cross-encoder re-rank.

    The fused shortlist is taken to `fuse_depth` before re-ranking, because the
    cross-encoder can only promote what the cheap stage already surfaced: too
    shallow a shortlist caps recall; too deep wastes the expensive scorer. The
    re-rank then reorders that shortlist and we cut to top_k.
    """

    def retrieve(query: str) -> list[str]:
        shortlist = hybrid_search(query, list(embed_query(query)), chunks, top_k=fuse_depth)
        if rerank_scorer is not None:
            shortlist = cross_encoder_rerank(query, shortlist, top_k=top_k, scorer=rerank_scorer)
        return [c.id for c in shortlist[:top_k]]

    return retrieve
