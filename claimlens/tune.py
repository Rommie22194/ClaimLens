"""Tune hybrid retrieval on the dev split only. Run: python -m claimlens.tune"""

import json

from claimlens.data import load_climate_fever, select_split
from claimlens.dense import DenseRetriever
from claimlens.evaluate import RESULTS_DIR, evaluate_retrieval
from claimlens.rerank import Reranker
from claimlens.retrieve import BM25Retriever, HybridRetriever

RRF_KS = (10, 30, 60, 100)
RERANK_DEPTHS = (20, 50, 100)
METRIC = "recall@5"  # the verdict step reads the top 5


def main() -> None:
    claims, corpus = load_climate_fever()
    dev = select_split(claims, "dev")
    hybrid = HybridRetriever([BM25Retriever(corpus), DenseRetriever(corpus, model="e5-small-v2")])

    def ids(retriever):
        return lambda q, k: [h.evidence.id for h in retriever.search(q, k)]

    runs = []
    for rrf_k in RRF_KS:
        hybrid.rrf_k = rrf_k
        runs.append({"retriever": "hybrid", "rrf_k": rrf_k} | evaluate_retrieval(ids(hybrid), dev))
        print(runs[-1])
    best_k = max((r for r in runs if r["retriever"] == "hybrid"), key=lambda r: r[METRIC])["rrf_k"]

    hybrid.rrf_k = best_k
    reranker = Reranker(hybrid)
    for depth in RERANK_DEPTHS:
        reranker.depth = depth
        runs.append({"retriever": "hybrid+rerank", "rrf_k": best_k, "rerank_depth": depth}
                    | evaluate_retrieval(ids(reranker), dev))
        print(runs[-1])
    best_depth = max((r for r in runs if r["retriever"] == "hybrid+rerank"), key=lambda r: r[METRIC])["rerank_depth"]

    out = RESULTS_DIR / "tuning_dev.json"
    summary = {"split": "dev", "metric": METRIC, "best_rrf_k": best_k, "best_rerank_depth": best_depth, "runs": runs}
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Best rrf_k={best_k}, rerank_depth={best_depth}. Saved to {out}")


if __name__ == "__main__":
    main()
