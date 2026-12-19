"""Noise experiment, end to end. Run: python -m claimlens.noise_eval

The same test claims go through the full pipeline (hybrid+rerank retrieval, NLI, tuned rule) in
four conditions:

- clean:      the original claim
- noisy:      the claim turned into a tweet-like post (all five noise types, seed 0)
- normalized: the noisy post after the rule normalizer
- model_normalized: the rule-normalized post corrected by a T5 model (claimlens/rewrite.py)

The rule stays the one tuned on clean dev claims, so only the input changes. Each condition reports
retrieval hit@5 and recall@5 (from the five passages NLI reads), and verdict accuracy and macro-F1,
all with 95% bootstrap CIs. Paired bootstrap differences say whether a drop or a recovery is
significant.
"""

import json
from dataclasses import replace

from claimlens.data import load_climate_fever, select_split
from claimlens.dense import CACHE_DIR
from claimlens.e2e import LABELS, judge_all, predict, score, scored
from claimlens.evaluate import RESULTS_DIR, bootstrap_ci, macro_f1, paired_bootstrap_diff
from claimlens.noise import NOISE_TYPES, noisy_claims
from claimlens.normalize import normalize_post
from claimlens.schema import Claim
from claimlens.verify import RULE

NOISE_SEED = 0
CONDITIONS = ("clean", "noisy", "normalized", "model_normalized")
COMPARISONS = (("noisy", "clean"), ("normalized", "noisy"), ("model_normalized", "noisy"),
               ("model_normalized", "normalized"), ("normalized", "clean"), ("model_normalized", "clean"))


def model_rewrites(posts: list[Claim], split: str, tag: str = "") -> dict[str, str]:
    """Rewrite every noisy post once with the T5 model; cached because it takes minutes on CPU.

    `tag` names a non-default noise setting (for example "typo") so its rewrites get their own cache.
    """
    from claimlens.rewrite import REWRITER_REVISION, Rewriter

    tag = f"-{tag}" if tag else ""
    path = CACHE_DIR / f"rewrites-{split}-noise{NOISE_SEED}{tag}-{REWRITER_REVISION[:8]}.json"
    if not path.exists():
        texts = Rewriter(keep_trailing_tags=True).rewrite_many([c.text for c in posts])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(zip((c.id for c in posts), texts)), ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def make_conditions(claims: list[Claim], rewrites: dict[str, str] | None = None) -> dict[str, list[Claim]]:
    noisy = noisy_claims(claims, seed=NOISE_SEED)
    conditions = {
        "clean": claims,
        "noisy": noisy,
        "normalized": [replace(c, text=normalize_post(c.text, keep_trailing_tags=True)) for c in noisy],
    }
    if rewrites is not None:
        conditions["model_normalized"] = [replace(c, text=rewrites[c.id]) for c in noisy]
    return conditions


def retrieval_scores(claims, judgments) -> dict:
    """Per-claim hit@5 and recall@5 for claims with gold evidence, from the passages NLI read."""
    with_gold = [c for c in claims if c.evidence_ids]
    hit, recall = [], []
    for c in with_gold:
        top = {j.hit.evidence.id for j in judgments[c.id]}
        found = len(top & set(c.evidence_ids))
        hit.append(float(found > 0))
        recall.append(found / len(c.evidence_ids))
    return {"hit": hit, "recall": recall}


def _mean_ci(values: list[float]) -> dict:
    mean = lambda _, v: sum(v) / len(v)
    return {"mean": round(sum(values) / len(values), 4), "ci95": bootstrap_ci(mean, values, values)}


def _paired_mean_diff(a: list[float], b: list[float]) -> dict:
    mean = lambda _, v: sum(v) / len(v)
    return paired_bootstrap_diff(mean, a, a, b)


def main() -> None:
    claims, _ = load_climate_fever()
    test_all = select_split(claims, "test")
    rewrites = model_rewrites(noisy_claims(test_all, seed=NOISE_SEED), "test")
    conditions = make_conditions(test_all, rewrites)
    judgments = {name: judge_all(cs, "test", name) for name, cs in conditions.items()}

    test = scored(test_all)
    gold = [c.label for c in test]
    preds = {name: predict(test, judgments[name], RULE) for name in CONDITIONS}
    retrieval = {name: retrieval_scores(test_all, judgments[name]) for name in CONDITIONS}
    f1 = lambda g, p: macro_f1(g, p, LABELS)

    result = {
        "split": "test", "claims_for_verdict": len(test),
        "claims_for_retrieval": len(retrieval["clean"]["hit"]),
        "noise": {"types": list(NOISE_TYPES), "seed": NOISE_SEED},
        "rule": vars(RULE), "retriever": "hybrid+rerank", "top_k": 5,
        "model_normalizer": "rule normalizer, then vennify/t5-base-grammar-correction",
        "examples": [{name: conditions[name][i].text for name in CONDITIONS} for i in range(3)],
        "conditions": {
            name: {
                "hit@5": _mean_ci(retrieval[name]["hit"]),
                "recall@5": _mean_ci(retrieval[name]["recall"]),
                "verdict": score(gold, preds[name]),
            }
            for name in CONDITIONS
        },
        "differences": {
            f"{a}_minus_{b}": {
                "hit@5": _paired_mean_diff(retrieval[a]["hit"], retrieval[b]["hit"]),
                "recall@5": _paired_mean_diff(retrieval[a]["recall"], retrieval[b]["recall"]),
                "macro_f1": paired_bootstrap_diff(f1, gold, preds[a], preds[b]),
            }
            for a, b in COMPARISONS
        },
    }
    out = RESULTS_DIR / "e2e_noisy.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("conditions", "differences")}, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
