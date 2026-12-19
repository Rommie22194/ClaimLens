from pathlib import Path

from claimlens.rerank import Reranker
from claimlens.retrieve import load_corpus
from claimlens.schema import Hit

CORPUS = load_corpus(Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl")


class _WorstFirst:
    """A base retriever that ranks the whole sample corpus with the relevant passage last."""

    def search(self, query, k=5):
        ordered = [e for e in CORPUS if e.id != "ev006"] + [e for e in CORPUS if e.id == "ev006"]
        return [Hit(e, 0.0) for e in ordered][:k]


def test_reranker_moves_relevant_passage_to_the_top():
    hits = Reranker(_WorstFirst(), depth=len(CORPUS)).search("Do volcanoes emit more CO2 than humans?", k=3)
    assert hits[0].evidence.id == "ev006"
    assert hits[0].relevant


def test_every_passage_is_off_topic_for_an_unrelated_post():
    hits = Reranker(_WorstFirst(), depth=len(CORPUS)).search("my cat learned to open the fridge today", k=5)
    assert len(hits) == 5 and not any(h.relevant for h in hits)
