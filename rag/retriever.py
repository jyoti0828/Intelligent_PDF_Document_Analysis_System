"""Retriever: embeds the question and pulls the top-k most similar chunks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .vector_store import VectorStore


@dataclass
class RetrievedChunk:
    text: str
    document: str
    page: int
    score: float


class Retriever:
    def __init__(self, store: VectorStore, embedder, top_k: int = 5):
        self.store = store
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, question: str, doc_hashes: List[str]) -> List[RetrievedChunk]:
        q_vec = self.embedder.encode([question])[0]
        hits = self.store.query(q_vec, self.top_k, doc_hashes)
        return [RetrievedChunk(**h) for h in hits]
