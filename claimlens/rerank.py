from claimlens.schema import Evidence, Hit

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_RELEVANCE = -5.0  # raw reranker score, tuned on Climate-FEVER dev, see results/offtopic.json


class Reranker:
    """Re-score the top `depth` hits of a base retriever with a cross-encoder that reads query and passage together.

    Hits below `depth` keep their base order after the reranked ones, so only the order of the list is meaningful.
    Reranked hits that score under `min_relevance` are marked not relevant.
    """

    def __init__(self, base, depth: int = 50, model: str = RERANKER_MODEL,
                 min_relevance: float = MIN_RELEVANCE):
        from sentence_transformers import CrossEncoder

        self.base, self.depth, self.min_relevance = base, depth, min_relevance
        self.model = CrossEncoder(model)

    def score(self, pairs: list[tuple[str, Evidence]]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, f"{e.title}. {e.text}") for query, e in pairs])]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = self.base.search(query, max(k, self.depth))
        head, tail = hits[: self.depth], hits[self.depth :]
        scores = self.score([(query, h.evidence) for h in head])
        reranked = [Hit(h.evidence, s, relevant=s >= self.min_relevance)
                    for h, s in sorted(zip(head, scores), key=lambda p: p[1], reverse=True)]
        return (reranked + tail)[:k]
