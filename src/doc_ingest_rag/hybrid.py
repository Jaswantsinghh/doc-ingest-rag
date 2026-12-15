"""Hybrid retrieval: dense + BM25 sparse, fused with Reciprocal Rank Fusion,
with an optional cross-encoder re-rank (LEARN.md step 3).

Why this is the biggest retrieval-quality lever:
  - Dense (embedding) search matches *meaning* but misses exact tokens: IDs, codes,
    error strings, rare names. "SKU-48213" embeds to nothing useful.
  - Sparse (BM25) matches *exact terms* but misses paraphrase ("car" vs "automobile").
  - Fusing both (RRF) gets recall from each without tuning a weight.
  - A cross-encoder then re-scores the shortlist with full query-document attention,
    which is far more accurate than cosine but too slow to run over the whole corpus,
    so you only run it on the fused top-N.
"""
from __future__ import annotations

from collections.abc import Callable

from .store import Chunk


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def bm25_ranking(query: str, chunks: list[Chunk]) -> list[int]:
    """Return chunk indices ranked by BM25 relevance, best first."""
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([_tokenize(c.text) for c in chunks])
    scores = bm25.get_scores(_tokenize(query))
    return sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)


def dense_ranking(query_embedding: list[float], chunks: list[Chunk]) -> list[int]:
    """Return chunk indices ranked by cosine similarity, best first."""
    import numpy as np

    matrix = np.array([c.embedding for c in chunks], dtype=np.float32)
    q = np.array(query_embedding, dtype=np.float32)
    sims = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
    return sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Fuse several rankings (each a best-first list of indices) via RRF.

    RRF score for an item = sum over rankings of 1 / (k + rank). Items that rank
    high in multiple lists win, and it needs no score normalisation across methods.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def hybrid_search(
    query: str, query_embedding: list[float], chunks: list[Chunk], top_k: int = 5
) -> list[Chunk]:
    """Dense + BM25, fused with RRF. Returns the top_k chunks."""
    if not chunks:
        return []
    dense = dense_ranking(query_embedding, chunks)
    sparse = bm25_ranking(query, chunks)
    fused = reciprocal_rank_fusion([dense, sparse])
    return [chunks[i] for i in fused[:top_k]]


def cross_encoder_rerank(
    query: str,
    chunks: list[Chunk],
    top_k: int | None = None,
    scorer: Callable[[str, str], float] | None = None,
) -> list[Chunk]:
    """Re-rank a shortlist with a cross-encoder.

    Pass `scorer(query, text) -> float` to inject a model (and for tests). If omitted,
    defaults to a sentence-transformers CrossEncoder (heavy, optional dependency).
    """
    if scorer is None:
        from sentence_transformers import CrossEncoder  # optional dep

        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        scorer = lambda q, t: float(model.predict([(q, t)])[0])  # noqa: E731

    ranked = sorted(chunks, key=lambda c: scorer(query, c.text), reverse=True)
    return ranked[:top_k] if top_k else ranked
