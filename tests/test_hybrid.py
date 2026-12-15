"""Hybrid retrieval tests: BM25, RRF, hybrid blend, and cross-encoder rerank."""
import pytest

pytest.importorskip("rank_bm25")

from doc_ingest_rag.hybrid import (
    bm25_ranking,
    cross_encoder_rerank,
    dense_ranking,
    hybrid_search,
    reciprocal_rank_fusion,
)
from doc_ingest_rag.store import Chunk


def _c(cid, text, emb):
    return Chunk(id=cid, text=text, doc_id="d", source="s", embedding=emb)


def test_bm25_finds_exact_rare_term():
    chunks = [
        _c("1", "the quick brown fox jumps", [1.0, 0.0]),
        _c("2", "qdrant stores vectors with a payload", [0.0, 1.0]),
        _c("3", "hello world example text", [0.5, 0.5]),
    ]
    order = bm25_ranking("qdrant payload", chunks)
    assert order[0] == 1  # the chunk with the exact terms ranks first


def test_dense_ranking_follows_cosine():
    chunks = [_c("1", "a", [1.0, 0.0]), _c("2", "b", [0.0, 1.0])]
    assert dense_ranking([1.0, 0.0], chunks)[0] == 0


def test_rrf_rewards_cross_method_agreement():
    # index 0 is top in both rankings -> must win the fusion
    fused = reciprocal_rank_fusion([[0, 1, 2], [0, 2, 1]])
    assert fused[0] == 0


def test_hybrid_search_returns_top_k_blending_both_signals():
    chunks = [
        _c("1", "alpha beta gamma", [1.0, 0.0]),   # dense-favoured for [1,0]
        _c("2", "delta epsilon zeta", [0.0, 1.0]),  # sparse-favoured for term "zeta"
    ]
    res = hybrid_search("zeta", [1.0, 0.0], chunks, top_k=2)
    assert len(res) == 2
    assert {c.id for c in res} == {"1", "2"}


def test_cross_encoder_rerank_uses_injected_scorer():
    chunks = [_c("1", "irrelevant", [0.0, 0.0]), _c("2", "the answer", [0.0, 0.0])]
    scorer = lambda q, t: 1.0 if "answer" in t else 0.0  # noqa: E731
    out = cross_encoder_rerank("what is the answer?", chunks, scorer=scorer)
    assert out[0].id == "2"
