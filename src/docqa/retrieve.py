"""A small vector index: embed every chunk once, then find the closest chunks to a question.

For a single PDF (hundreds of chunks) a plain matrix multiply is instant, so there's no
need for a vector database here. Swapping in FAISS would only change `search`.
"""

from typing import Callable

import numpy as np

from docqa.ingest import Chunk

Embedder = Callable[[list[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embed: Embedder):
        self.chunks = chunks
        self.embed = embed
        self.vectors = self._normalize(embed([c.text for c in chunks]))

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

    def search(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = self._normalize(self.embed([question]))[0]
        scores = self.vectors @ q  # cosine similarity, since everything is unit length
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]
