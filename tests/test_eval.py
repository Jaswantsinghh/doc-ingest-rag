"""Retrieval-eval tests: hit-rate@k, MRR, and the before/after re-rank comparison."""
from doc_ingest_rag.eval import (
    EvalCase,
    compare,
    evaluate,
    hit_rate_at_k,
    reciprocal_rank,
)


def test_hit_rate_counts_any_relevant_in_top_k():
    assert hit_rate_at_k(["a", "b", "c"], {"c"}, k=3) == 1.0
    assert hit_rate_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0  # c is below the cutoff
    assert hit_rate_at_k(["a", "b"], {"z"}, k=5) == 0.0


def test_reciprocal_rank_rewards_higher_placement():
    assert reciprocal_rank(["x", "a", "b"], {"x"}) == 1.0        # first -> 1/1
    assert reciprocal_rank(["a", "x", "b"], {"x"}) == 0.5        # second -> 1/2
    assert reciprocal_rank(["a", "b", "c"], {"x"}) == 0.0        # absent -> 0


def test_evaluate_averages_over_cases():
    cases = [EvalCase("q1", {"a"}), EvalCase("q2", {"b"})]
    # retriever that always returns a's doc first, then b
    retriever = lambda q: ["a", "b", "c"]  # noqa: E731
    res = evaluate(cases, retriever, k=1)
    assert res.n == 2
    assert res.hit_rate == 0.5           # q1 hits at k=1, q2 misses (b is rank 2)
    assert res.mrr == (1.0 + 0.5) / 2    # q1 rank1, q2 rank2


def test_evaluate_empty_cases_is_safe():
    res = evaluate([], lambda q: [], k=5)
    assert res.n == 0 and res.hit_rate == 0.0 and res.mrr == 0.0


def test_compare_shows_rerank_lift():
    # A relevant chunk that dense buries at rank 3 but a re-rank lifts to rank 1.
    cases = [EvalCase("find the answer", {"gold"})]
    dense_only = lambda q: ["noise1", "noise2", "gold"]      # noqa: E731
    reranked = lambda q: ["gold", "noise1", "noise2"]        # noqa: E731
    out = compare(cases, baseline=dense_only, candidate=reranked, k=5)
    # Both retrieve it within k, so hit-rate@5 ties...
    assert out["baseline"].hit_rate == out["candidate"].hit_rate == 1.0
    # ...but MRR exposes the win the re-rank actually delivered.
    assert out["candidate"].mrr > out["baseline"].mrr
    assert out["baseline"].mrr == 1.0 / 3
    assert out["candidate"].mrr == 1.0
