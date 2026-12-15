import argparse
import json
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
