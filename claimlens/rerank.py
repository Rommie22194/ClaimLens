from claimlens.schema import Hit

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Re-score the top `depth` hits of a base retriever with a cross-encoder that reads query and passage together.

    Hits below `depth` keep their base order after the reranked ones, so only the order of the list is meaningful.
    """

    def __init__(self, base, depth: int = 50, model: str = RERANKER_MODEL):
        from sentence_transformers import CrossEncoder

        self.base, self.depth = base, depth
        self.model = CrossEncoder(model)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = self.base.search(query, max(k, self.depth))
        head, tail = hits[: self.depth], hits[self.depth :]
        scores = self.model.predict([(query, f"{h.evidence.title}. {h.evidence.text}") for h in head])
        reranked = [Hit(h.evidence, float(s)) for h, s in sorted(zip(head, scores), key=lambda p: p[1], reverse=True)]
        return (reranked + tail)[:k]
