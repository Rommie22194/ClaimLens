"""End-to-end verdict evaluation. Run: python -m claimlens.e2e

1. Retrieve and judge every dev and test claim once, caching the NLI probabilities.
2. Tune the verdict rule on dev only.
3. Report accuracy and macro-F1 on test with 95% bootstrap confidence intervals, next to a
   majority-class baseline, a claim-only TF-IDF + logistic regression baseline, and the
   untuned zero-shot rule.
"""

import json
from collections import Counter
from itertools import product

from claimlens.data import load_climate_fever, select_split
from claimlens.dense import CACHE_DIR
from claimlens.evaluate import RESULTS_DIR, accuracy, bootstrap_ci, macro_f1, paired_bootstrap_diff
from claimlens.retrieve import RERANK_DEPTH, RRF_K, build_retriever
from claimlens.schema import Claim, Evidence, Hit, Judgment, Verdict
from claimlens.verify import TOP_K, NLIVerifier, Rule, decide

LABELS = (Verdict.SUPPORTS, Verdict.REFUTES, Verdict.NOT_ENOUGH_INFO)
SUPPORT_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
REFUTE_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 1.01)
TOP_M_GRID = (1, 2, 3, 5)


def scored(claims: list[Claim]) -> list[Claim]:
    """The system answers three labels, so DISPUTED claims are left out of the main evaluation."""
    return [c for c in claims if c.label in LABELS]


def judge_all(claims: list[Claim], split: str, condition: str = "clean") -> dict[str, list[Judgment]]:
    """Retrieve and run NLI once per claim; cache the probabilities so rule tuning is instant.

    `condition` names what was done to the claim text (clean, noisy, ...) and keys the cache.
    """
    tag = "" if condition == "clean" else f"-{condition}"
    path = CACHE_DIR / f"judgments-{split}{tag}-hybrid+rerank-rrf{RRF_K}-d{RERANK_DEPTH}-k{TOP_K}.json"
    if not path.exists():
        _, corpus = load_climate_fever()
        retriever, verifier = build_retriever("hybrid+rerank", corpus), NLIVerifier()
        rows = {}
        for claim in claims:
            judgments = verifier.judge(claim.text, retriever.search(claim.text, TOP_K))
            rows[claim.id] = [[j.hit.evidence.id, j.entailment, j.contradiction, j.neutral] for j in judgments]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {cid: [Judgment(Hit(Evidence(eid, "", ""), 0.0), e, c, n) for eid, e, c, n in row]
            for cid, row in rows.items()}


def predict(claims: list[Claim], judgments: dict, rule: Rule) -> list[Verdict]:
    return [decide(judgments[c.id], rule)[0] for c in claims]


def score(gold: list, pred: list) -> dict:
    f1 = lambda g, p: macro_f1(g, p, LABELS)
    return {
        "accuracy": round(accuracy(gold, pred), 4),
        "accuracy_ci95": bootstrap_ci(accuracy, gold, pred),
        "macro_f1": round(f1(gold, pred), 4),
        "macro_f1_ci95": bootstrap_ci(f1, gold, pred),
        "predicted": {v.value: pred.count(v) for v in LABELS},
    }


def confusion(gold: list, pred: list) -> dict:
    counts = Counter(zip(gold, pred))
    return {g.value: {p.value: counts[(g, p)] for p in LABELS} for g in LABELS}


def tune(dev: list[Claim], judgments: dict) -> tuple[Rule, list[dict]]:
    gold = [c.label for c in dev]
    runs = []
    for support, refute, top_m in product(SUPPORT_GRID, REFUTE_GRID, TOP_M_GRID):
        rule = Rule(support, refute, top_m)
        f1 = macro_f1(gold, predict(dev, judgments, rule), LABELS)
        runs.append({"support": support, "refute": refute, "top_m": top_m, "macro_f1": round(f1, 4)})
    best = max(runs, key=lambda r: r["macro_f1"])
    return Rule(best["support"], best["refute"], best["top_m"]), runs


def claim_only_baseline(dev: list[Claim], test: list[Claim]) -> list[Verdict]:
    """TF-IDF + logistic regression on the claim text alone, trained on dev. It never sees evidence."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline

    model = GridSearchCV(
        make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      LogisticRegression(max_iter=2000, class_weight="balanced")),
        {"logisticregression__C": [0.1, 1, 10]}, scoring="f1_macro", cv=5,
    )
    model.fit([c.text for c in dev], [c.label.value for c in dev])
    return [Verdict(p) for p in model.predict([c.text for c in test])]


def main() -> None:
    claims, _ = load_climate_fever()
    dev_all, test_all = select_split(claims, "dev"), select_split(claims, "test")
    dev, test = scored(dev_all), scored(test_all)
    dev_j, test_j = judge_all(dev_all, "dev"), judge_all(test_all, "test")

    rule, runs = tune(dev, dev_j)
    (RESULTS_DIR / "verdict_tuning_dev.json").write_text(json.dumps(
        {"split": "dev", "claims": len(dev), "metric": "macro_f1", "best": vars(rule),
         "zero_shot": next(r for r in runs if (r["support"], r["refute"], r["top_m"]) == (0.5, 0.5, 5)),
         "runs": runs}, indent=2) + "\n", encoding="utf-8")

    gold = [c.label for c in test]
    majority = Counter(c.label for c in dev).most_common(1)[0][0]
    tuned = predict(test, test_j, rule)
    zero_shot = predict(test, test_j, Rule())
    claim_only = claim_only_baseline(dev, test)
    f1 = lambda g, p: macro_f1(g, p, LABELS)
    disputed_as_nei = [Verdict.NOT_ENOUGH_INFO if c.label is Verdict.DISPUTED else c.label for c in test_all]
    result = {
        "split": "test", "input": "clean", "claims": len(test), "excluded_disputed": len(test_all) - len(test),
        "retriever": f"hybrid+rerank (rrf_k={RRF_K}, rerank_depth={RERANK_DEPTH})", "top_k": TOP_K,
        "rule": vars(rule),
        "systems": {
            "majority_class": score(gold, [majority] * len(test)),
            "claim_only_tfidf_logreg": score(gold, claim_only),
            "nli_zero_shot_rule": score(gold, zero_shot),
            "nli_tuned_rule": score(gold, tuned),
        },
        "macro_f1_differences": {
            "nli_tuned_minus_claim_only": paired_bootstrap_diff(f1, gold, tuned, claim_only),
            "nli_tuned_minus_zero_shot": paired_bootstrap_diff(f1, gold, tuned, zero_shot),
        },
        "nli_tuned_rule_confusion": confusion(gold, tuned),
        "nli_tuned_rule_disputed_as_nei": score(disputed_as_nei, predict(test_all, test_j, rule)),
    }
    out = RESULTS_DIR / "e2e_clean_test.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
