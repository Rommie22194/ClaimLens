from claimlens.ablation import diff, per_claim, to_markdown
from claimlens.noise import NOISE_TYPES


def test_per_claim_hit_and_recall_use_only_the_top_five():
    assert per_claim(["x", "a", "y", "z", "w", "b"], ("a", "b")) == (1.0, 0.5)
    assert per_claim(["x"] * 5 + ["a"], ("a",)) == (0.0, 0.0)


def test_diff_is_significant_only_for_a_real_gap():
    assert diff([1.0] * 50 + [0.0] * 50, [0.0] * 100)["significant"]
    assert not diff([1.0, 0.0] * 50, [0.0, 1.0] * 50)["significant"]


def test_markdown_marks_significant_differences_in_bold():
    c = {"mean": 0.5, "ci95": (0.4, 0.6)}
    sig = {"diff": -0.1, "ci95": (-0.15, -0.05), "significant": True}
    tie = {"diff": 0.01, "ci95": (-0.02, 0.04), "significant": False}
    retrievers = ("bm25", "e5-small-v2", "hybrid", "hybrid+rerank")
    result = {
        "claims": 3, "noise_seed": 0,
        "cells": {r: {k: {"recall@5": c, "hit@5": c} for k in ("clean", "noisy", "rule", "model")} for r in retrievers},
        "differences": {r: {k: {"recall@5": sig, "hit@5": tie}
                            for k in ("noisy-clean", "rule-noisy", "model-noisy", "model-rule")} for r in retrievers},
        "by_type": {r: {t: {"noisy": c, "rule": c, "loss": sig, "recovered": tie} for t in NOISE_TYPES} for r in retrievers},
    }
    md = to_markdown(result)
    assert "**-0.100 [-0.150, -0.050]**" in md
    assert "+0.010 [-0.020, +0.040] |" in md and "**+0.010" not in md
    assert "not run" in md
