import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from claimlens.schema import Evidence, Hit

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def load_corpus(path: Path) -> list[Evidence]:
    with open(path, encoding="utf-8") as f:
        return [Evidence(**json.loads(line)) for line in f if line.strip()]


class BM25Retriever:
    def __init__(self, corpus: list[Evidence]):
        self.corpus = corpus
        self.index = BM25Okapi([tokenize(f"{e.title} {e.text}") for e in corpus])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [Hit(self.corpus[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (rrf_k + rank of d).

    Fusing ranks rather than scores avoids mixing BM25 and cosine scales.
    """

    def __init__(self, retrievers: list, rrf_k: int = 60, pool: int = 100):
        self.retrievers, self.rrf_k, self.pool = retrievers, rrf_k, pool

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        evidence: dict[str, Evidence] = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, max(k, self.pool)), 1):
                fused[hit.evidence.id] = fused.get(hit.evidence.id, 0.0) + 1 / (self.rrf_k + rank)
                evidence[hit.evidence.id] = hit.evidence
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(evidence[eid], fused[eid]) for eid in ranked]


RETRIEVERS = ("bm25", "e5-small-v2", "minilm", "hybrid", "hybrid+rerank")
RRF_K = 10  # tuned on dev, see results/tuning_dev.json
RERANK_DEPTH = 50  # tuned on dev


def build_retriever(name: str, corpus: list[Evidence], rrf_k: int = RRF_K, rerank_depth: int = RERANK_DEPTH):
    if name == "bm25":
        return BM25Retriever(corpus)
    from claimlens.dense import DenseRetriever

    if name in ("hybrid", "hybrid+rerank"):
        hybrid = HybridRetriever([BM25Retriever(corpus), DenseRetriever(corpus, model="e5-small-v2")], rrf_k=rrf_k)
        if name == "hybrid":
            return hybrid
        from claimlens.rerank import Reranker

        return Reranker(hybrid, depth=rerank_depth)
    return DenseRetriever(corpus, model=name)
