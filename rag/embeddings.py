"""Sentence-Transformers embedder (same model as Round 1B)."""
from __future__ import annotations

from typing import List

MODEL_NAME = "multi-qa-MiniLM-L6-cos-v1"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # lazy: keeps other modes light
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> List[List[float]]:
        # normalised vectors => cosine similarity == dot product
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()
