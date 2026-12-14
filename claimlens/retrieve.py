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


RETRIEVERS = ("bm25", "e5-small-v2", "minilm")


def build_retriever(name: str, corpus: list[Evidence]):
    if name == "bm25":
        return BM25Retriever(corpus)
    from claimlens.dense import DenseRetriever

    return DenseRetriever(corpus, model=name)
