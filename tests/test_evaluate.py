import pytest

from claimlens.evaluate import (
    accuracy, bootstrap_ci, evaluate_retrieval, macro_f1, paired_bootstrap_diff, recall_at_k, reciprocal_rank,
)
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


def test_macro_f1_weights_every_label_equally():
    gold = ["S", "S", "S", "S", "R"]
    always_s = ["S"] * 5
    assert accuracy(gold, always_s) == 0.8
    # S: precision 0.8, recall 1 -> F1 0.889; R: never predicted -> F1 0. Mean = 0.444.
    assert macro_f1(gold, always_s, ["S", "R"]) == pytest.approx(0.4444, abs=1e-4)
    assert macro_f1(gold, gold, ["S", "R"]) == 1.0


def test_bootstrap_ci_is_reproducible_and_brackets_the_point_estimate():
    gold = ["S", "R"] * 50
    pred = ["S", "S"] * 50
    lo, hi = bootstrap_ci(accuracy, gold, pred, n=500)
    assert (lo, hi) == bootstrap_ci(accuracy, gold, pred, n=500)
    assert lo <= accuracy(gold, pred) <= hi
    assert hi - lo < 0.25


def test_paired_bootstrap_flags_a_clear_difference_but_not_a_tie():
    gold = ["S", "R"] * 50
    perfect, half = list(gold), ["S"] * 100
    assert paired_bootstrap_diff(accuracy, gold, perfect, half, n=300)["significant"]
    assert not paired_bootstrap_diff(accuracy, gold, half, list(half), n=300)["significant"]
