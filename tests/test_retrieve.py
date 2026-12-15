from pathlib import Path

from claimlens.normalize import normalize_post
from claimlens.retrieve import BM25Retriever, HybridRetriever, load_corpus
from claimlens.schema import Hit

CORPUS = load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl")


def test_finds_relevant_evidence_for_noisy_post():
    retriever = BM25Retriever(CORPUS)
    post = "lol volcanoes emit WAY more CO2 than humans 🌋 #ClimateScam https://t.co/x"
    hits = retriever.search(normalize_post(post), k=3)
    assert hits[0].evidence.id == "ev006"


def test_returns_nothing_for_unrelated_query():
    assert BM25Retriever(CORPUS).search("pizza recipe", k=3) == []


class _Fixed:
    """A stand-in retriever that always returns the same ranking."""

    def __init__(self, ids):
        self.hits = [Hit(next(e for e in CORPUS if e.id == i), 1.0) for i in ids]

    def search(self, query, k=5):
        return self.hits[:k]


def test_hybrid_prefers_evidence_both_retrievers_rank_high():
    a = _Fixed(["ev001", "ev006", "ev002"])
    b = _Fixed(["ev003", "ev006", "ev004"])
    hits = HybridRetriever([a, b], rrf_k=60).search("anything", k=3)
    assert hits[0].evidence.id == "ev006"
    assert {h.evidence.id for h in hits[1:]} == {"ev001", "ev003"}
