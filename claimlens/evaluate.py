import argparse
import json
import random
from pathlib import Path

from claimlens.data import load_climate_fever, select_split
from claimlens.retrieve import RETRIEVERS, build_retriever
from claimlens.schema import Claim

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
KS = (1, 5, 10, 20)
DEPTH = 100


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """Fraction of the gold evidence found in the top k results."""
    return len(gold.intersection(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    """1 / rank of the first gold result, or 0 if none was retrieved."""
    return next((1 / rank for rank, eid in enumerate(ranked, 1) if eid in gold), 0.0)


def accuracy(gold: list, pred: list) -> float:
    return sum(g == p for g, p in zip(gold, pred)) / len(gold)


def macro_f1(gold: list, pred: list, labels) -> float:
    """Unweighted mean of per-label F1, so a rare label counts as much as a common one."""
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        predicted, actual = pred.count(label), gold.count(label)
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def bootstrap_ci(metric, gold: list, pred: list, n: int = 1000, seed: int = 0, level: float = 0.95) -> tuple:
    """Percentile bootstrap: resample claims with replacement and recompute the metric."""
    rng = random.Random(seed)
    size = len(gold)
    values = []
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        values.append(metric([gold[i] for i in idx], [pred[i] for i in idx]))
    values.sort()
    lo, hi = values[int((1 - level) / 2 * n)], values[int((1 + level) / 2 * n) - 1]
    return round(lo, 4), round(hi, 4)


def paired_bootstrap_diff(metric, gold: list, pred_a: list, pred_b: list, n: int = 1000, seed: int = 0,
                          level: float = 0.95) -> dict:
    """metric(a) - metric(b) with a CI from resampling the same claims for both systems.

    If the interval excludes 0, the difference is significant at the given level.
    """
    rng = random.Random(seed)
    size = len(gold)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        g = [gold[i] for i in idx]
        diffs.append(metric(g, [pred_a[i] for i in idx]) - metric(g, [pred_b[i] for i in idx]))
    diffs.sort()
    lo, hi = diffs[int((1 - level) / 2 * n)], diffs[int((1 + level) / 2 * n) - 1]
    return {"diff": round(metric(gold, pred_a) - metric(gold, pred_b), 4), "ci95": (round(lo, 4), round(hi, 4)),
            "significant": lo > 0 or hi < 0}


def evaluate_retrieval(search, claims: list[Claim], ks=KS, depth: int = DEPTH) -> dict:
    """Score a search function (query, k) -> ranked evidence ids on claims that have gold evidence."""
    scored = [c for c in claims if c.evidence_ids]
    totals = {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0}
    for claim in scored:
        ranked, gold = search(claim.text, depth), set(claim.evidence_ids)
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(ranked, gold, k)
        totals["mrr"] += reciprocal_rank(ranked, gold)
    return {"claims": len(scored), "depth": depth} | {m: round(v / len(scored), 4) for m, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(prog="claimlens.evaluate", description="Evaluate retrieval on Climate-FEVER.")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    parser.add_argument("--split", choices=["test", "dev", "all"], default="test",
                        help="Report on test. Tune on dev only.")
    args = parser.parse_args()

    claims, corpus = load_climate_fever()
    claims = select_split(claims, args.split)
    retriever = build_retriever(args.retriever, corpus)
    metrics = evaluate_retrieval(lambda q, k: [h.evidence.id for h in retriever.search(q, k)], claims)
    result = {"retriever": args.retriever, "input": "clean", "dataset": "climate-fever", "split": args.split} | metrics

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{args.retriever}_{args.split}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
