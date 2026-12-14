import hashlib
from pathlib import Path

import numpy as np

from claimlens.schema import Evidence, Hit

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

# name -> (Hugging Face model id, query prefix, passage prefix)
MODELS = {
    "e5-small-v2": ("intfloat/e5-small-v2", "query: ", "passage: "),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
}


class DenseRetriever:
    def __init__(self, corpus: list[Evidence], model: str = "e5-small-v2", cache_dir: Path | None = CACHE_DIR):
        from sentence_transformers import SentenceTransformer

        model_id, self.query_prefix, passage_prefix = MODELS[model]
        self.corpus = corpus
        self.encoder = SentenceTransformer(model_id)
        passages = [f"{passage_prefix}{e.title}. {e.text}" for e in corpus]
        self.matrix = self._load_or_encode(passages, model, cache_dir)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)

    def _load_or_encode(self, passages: list[str], model: str, cache_dir: Path | None) -> np.ndarray:
        if cache_dir is None:
            return self._encode(passages)
        key = hashlib.sha1("\n".join(e.id for e in self.corpus).encode()).hexdigest()[:12]
        path = cache_dir / f"{model}-{key}.npy"
        if path.exists():
            return np.load(path)
        matrix = self._encode(passages)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        return matrix

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.matrix @ self._encode([f"{self.query_prefix}{query}"])[0]
        top = np.argsort(-scores)[:k]
        return [Hit(self.corpus[i], float(scores[i])) for i in top]
