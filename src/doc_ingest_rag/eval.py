"""Retrieval evaluation: hit-rate@k and MRR, with a before/after re-rank harness
(LEARN.md step 3, the "measure hit-rate before/after" follow-up).

Why this module exists: tuning retrieval by eyeballing a few queries is how you
ship a RAG system that feels fine in the demo and misses in production. The only
honest way to say "hybrid + re-rank helped" is to measure it on a labelled set.

The metrics here are deliberately the two that matter most for a retrieve-then-read
pipeline:

  - **hit-rate@k** (a.k.a. recall@k here): did *any* relevant chunk make the top k?
    This is the ceiling on answer quality: if the right chunk is not in the context
    window, the generator cannot use it, however good the model is.
  - **MRR** (mean reciprocal rank): how *high* did the first relevant chunk land?
    1/rank, averaged over queries. Rewards putting the answer at position 1, which
    is exactly what re-ranking is supposed to buy you.

Both take a ranked list of chunk ids and a set of relevant ids per query, so they
are agnostic to how the ranking was produced (dense, sparse, fused, re-ranked).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass
class EvalCase:
    """One labelled query: the text, and the chunk ids that answer it."""

    query: str
    relevant_ids: set[str]


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if any relevant id is in the top k, else 0.0 (per-query)."""
    return 1.0 if relevant_ids & set(ranked_ids[:k]) else 0.0


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant id (1-indexed), or 0.0 if none appear."""
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


@dataclass
class EvalResult:
    hit_rate: float
    mrr: float
    n: int

    def __str__(self) -> str:
        return f"hit-rate@k={self.hit_rate:.3f}  MRR={self.mrr:.3f}  (n={self.n})"


def evaluate(
    cases: Sequence[EvalCase],
    retriever: Callable[[str], Sequence[str]],
    k: int = 5,
) -> EvalResult:
    """Run `retriever(query) -> ranked chunk ids` over every case and average.

    `retriever` returns a best-first list of chunk ids; keeping the metric decoupled
    from the retriever is what lets you A/B dense vs hybrid vs re-ranked with the
    same harness.
    """
    if not cases:
        return EvalResult(hit_rate=0.0, mrr=0.0, n=0)
    hits = 0.0
    rr = 0.0
    for case in cases:
        ranked = list(retriever(case.query))
        hits += hit_rate_at_k(ranked, case.relevant_ids, k)
        rr += reciprocal_rank(ranked, case.relevant_ids)
    n = len(cases)
    return EvalResult(hit_rate=hits / n, mrr=rr / n, n=n)


def compare(
    cases: Sequence[EvalCase],
    baseline: Callable[[str], Sequence[str]],
    candidate: Callable[[str], Sequence[str]],
    k: int = 5,
) -> dict[str, EvalResult]:
    """Evaluate two retrievers on the same cases so the lift is directly readable.

    Typical use: baseline = dense-only, candidate = hybrid + cross-encoder re-rank.
    Returns {"baseline", "candidate"}; the caller prints the delta.
    """
    return {
        "baseline": evaluate(cases, baseline, k),
        "candidate": evaluate(cases, candidate, k),
    }
