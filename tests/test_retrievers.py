"""Retriever tests + an end-to-end eval showing hybrid + re-rank beats dense-only.

The scenario is the canonical failure of dense-only search: a query whose answer
lives in a chunk that mentions an exact, rare token (an id) the embedding can't
represent. Dense buries it; BM25 surfaces it; the fused + re-ranked retriever
lands it at the top. The eval harness turns that into a measurable MRR lift.
"""
import pytest

pytest.importorskip("rank_bm25")

from doc_ingest_rag.eval import EvalCase, compare
from doc_ingest_rag.retrievers import dense_retriever, hybrid_retriever
from doc_ingest_rag.store import Chunk


def _c(cid, text, emb):
    return Chunk(id=cid, text=text, doc_id="d", source="s", embedding=emb)


# Two-dim "embeddings": the query embeds near the generic chunks, far from the
# one that actually answers it (which is only reachable via its exact token).
CHUNKS = [
    _c("generic1", "an overview of vector databases and search", [1.0, 0.0]),
    _c("generic2", "notes on embeddings and semantic similarity", [0.9, 0.1]),
    _c("answer", "incident SKU-48213 root cause and resolution", [0.0, 1.0]),
]

# query embedding sits with the generic chunks, NOT the answer chunk
EMB = {"what caused SKU-48213": [1.0, 0.0]}


def _embed(q):
    return EMB.get(q, [1.0, 0.0])


def test_dense_retriever_buries_exact_token_chunk():
    retrieve = dense_retriever(CHUNKS, _embed, top_k=3)
    ranked = retrieve("what caused SKU-48213")
    assert ranked[0] != "answer"  # dense alone can't find the exact-token chunk


def test_hybrid_retriever_surfaces_exact_token_chunk():
    retrieve = hybrid_retriever(CHUNKS, _embed, top_k=3)
    ranked = retrieve("what caused SKU-48213")
    assert "answer" in ranked  # BM25 side rescues the exact token


def test_rerank_lifts_answer_to_top():
    # a toy cross-encoder that recognises the exact token match
    scorer = lambda q, t: 1.0 if "SKU-48213" in t else 0.0  # noqa: E731
    retrieve = hybrid_retriever(CHUNKS, _embed, top_k=3, rerank_scorer=scorer)
    assert retrieve("what caused SKU-48213")[0] == "answer"


def test_eval_quantifies_hybrid_rerank_lift_over_dense():
    cases = [EvalCase("what caused SKU-48213", {"answer"})]
    scorer = lambda q, t: 1.0 if "SKU-48213" in t else 0.0  # noqa: E731
    out = compare(
        cases,
        baseline=dense_retriever(CHUNKS, _embed, top_k=3),
        candidate=hybrid_retriever(CHUNKS, _embed, top_k=3, rerank_scorer=scorer),
        k=3,
    )
    assert out["candidate"].mrr > out["baseline"].mrr
    assert out["candidate"].hit_rate >= out["baseline"].hit_rate
