from pathlib import Path

from claimlens.normalize import normalize_post
from claimlens.retrieve import BM25Retriever, load_corpus

CORPUS = load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl")


def test_finds_relevant_evidence_for_noisy_post():
    retriever = BM25Retriever(CORPUS)
    post = "lol volcanoes emit WAY more CO2 than humans 🌋 #ClimateScam https://t.co/x"
    hits = retriever.search(normalize_post(post), k=3)
    assert hits[0].evidence.id == "ev006"


def test_returns_nothing_for_unrelated_query():
    assert BM25Retriever(CORPUS).search("pizza recipe", k=3) == []
