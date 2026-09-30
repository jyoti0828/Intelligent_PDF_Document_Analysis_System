"""ChromaDB-backed vector store with on-disk persistence."""
from __future__ import annotations

from typing import Dict, List

from .chunking import Chunk

_BATCH = 500


class VectorStore:
    def __init__(self, persist_dir: str = ".rag_index", collection: str = "pdf_chunks"):
        import chromadb  # lazy import

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
    def close(self) -> None:
        """Release Chroma resources so Windows can delete the persistent index."""
        if self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()

        self._col = None
        self._client = None

    def has_document(self, doc_hash: str) -> bool:
        return bool(self._col.get(where={"doc_hash": doc_hash}, limit=1, include=[])["ids"])

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]], doc_hash: str) -> None:
        for i in range(0, len(chunks), _BATCH):
            part = chunks[i:i + _BATCH]
            self._col.add(
                ids=[f"{doc_hash}:{c.chunk_index}" for c in part],
                embeddings=embeddings[i:i + _BATCH],
                documents=[c.text for c in part],
                metadatas=[
                    {"doc_hash": doc_hash, "document": c.document, "page": c.page} for c in part
                ],
            )

    def query(self, query_embedding: List[float], top_k: int, doc_hashes: List[str]) -> List[Dict]:
        where = (
            {"doc_hash": doc_hashes[0]}
            if len(doc_hashes) == 1
            else {"doc_hash": {"$in": list(doc_hashes)}}
        )
        available = len(self._col.get(where=where, include=[])["ids"])
        if available == 0:
            return []
        res = self._col.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, available),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(
                {
                    "text": text,
                    "document": meta["document"],
                    "page": int(meta["page"]),
                    "score": 1.0 - float(dist),   # cosine distance -> similarity
                }
            )
        return hits
