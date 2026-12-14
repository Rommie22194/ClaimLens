import pytest

from claimlens.evaluate import evaluate_retrieval, recall_at_k, reciprocal_rank
from claimlens.schema import Claim


def test_recall_counts_gold_found_in_top_k():
    ranked = ["a", "x", "b", "y"]
    assert recall_at_k(ranked, {"a", "b"}, 1) == 0.5
    assert recall_at_k(ranked, {"a", "b"}, 3) == 1.0


def test_reciprocal_rank_uses_first_gold_hit():
    assert reciprocal_rank(["x", "y", "b"], {"b", "z"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"b"}) == 0.0


def test_evaluate_skips_claims_without_gold():
    claims = [
        Claim("1", "q1", evidence_ids=("a",)),
        Claim("2", "q2", evidence_ids=("b",)),
        Claim("3", "q3"),
    ]
    rankings = {"q1": ["a", "b"], "q2": ["a", "b"]}
    result = evaluate_retrieval(lambda q, k: rankings[q][:k], claims, ks=(1,), depth=2)
    assert result == {"claims": 2, "depth": 2, "recall@1": 0.5, "mrr": 0.75}
