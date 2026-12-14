from pathlib import Path

from claimlens.dense import DenseRetriever
from claimlens.retrieve import load_corpus

CORPUS = load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl")


def test_finds_paraphrase_with_no_shared_words():
    retriever = DenseRetriever(CORPUS, cache_dir=None)
    hits = retriever.search("reefs are dying because oceans got hotter", k=3)
    assert hits[0].evidence.id == "ev009"
