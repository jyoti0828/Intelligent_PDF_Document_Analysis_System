"""End-to-end RAG pipeline: index PDFs, retrieve chunks, ask the LLM, return answer + sources."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .chunking import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS, chunk_pdf
from .prompt import NOT_FOUND, build_prompt
from .retriever import RetrievedChunk, Retriever
from .vector_store import VectorStore

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_CITATION_STRIP = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_NOT_AVAILABLE = re.compile(r"not available in the (provided )?documents?|could not find|cannot find|no information", re.I)


@dataclass
class RAGResult:
    question: str
    answer: str                      # answer text with [n] markers removed
    raw_answer: str                  # exactly what the LLM returned
    sources: List[Dict]              # [{"document": str, "page": int}, ...]
    sources_are_cited: bool          # False => fell back to "all retrieved chunks"
    retrieved: List[RetrievedChunk] = field(default_factory=list)


def _doc_hash(pdf_path: str, model_name: str, max_words: int, overlap_words: int) -> str:
    """Hash of file content + chunking/embedding config, so changed settings re-index."""
    h = hashlib.sha1()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    h.update(f"|{model_name}|{max_words}|{overlap_words}".encode())
    return h.hexdigest()[:20]


def extract_sources(raw_answer: str, retrieved: List[RetrievedChunk]):
    """Map [n] citations in the answer back to (document, page). Returns (sources, cited)."""
    if raw_answer.strip().startswith(NOT_FOUND):
        return [], True
    groups = _CITATION.findall(raw_answer)
    if not groups and _NOT_AVAILABLE.search(raw_answer[:200]):
        return [], True          # paraphrased "not available" with no citations
    cited: List[int] = []
    for group in groups:
        for n in re.split(r"\s*,\s*", group):
            n = int(n)
            if 1 <= n <= len(retrieved) and n not in cited:
                cited.append(n)
    chosen = [retrieved[n - 1] for n in cited] if cited else list(retrieved)
    sources, seen = [], set()
    for c in chosen:
        key = (c.document, c.page)
        if key not in seen:
            seen.add(key)
            sources.append({"document": c.document, "page": c.page})
    return sources, bool(cited)


class RAGPipeline:
    def __init__(
        self,
        persist_dir: str = ".rag_index",
        embedder=None,
        llm=None,
        top_k: int = 4,
        max_words: int = DEFAULT_MAX_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
    ):
        self.persist_dir = persist_dir
        self._embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.max_words = max_words
        self.overlap_words = overlap_words
        self._store: Optional[VectorStore] = None

    # lazy so importing this module stays cheap and tests can inject fakes
    @property
    def embedder(self):
        if self._embedder is None:
            from .embeddings import Embedder
            self._embedder = Embedder()
        return self._embedder

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore(self.persist_dir)
        return self._store

    def close(self) -> None:
        """Release persistent vector-store resources."""
        if self._store is not None:
            self._store.close()
            self._store = None
    def _model_name(self) -> str:
        return getattr(self.embedder, "model_name", "custom")

    def index_pdf(self, pdf_path: str):
        """Chunk + embed + store one PDF. Returns (doc_hash, n_chunks_or_None_if_cached)."""
        doc_hash = _doc_hash(pdf_path, self._model_name(), self.max_words, self.overlap_words)
        if self.store.has_document(doc_hash):
            return doc_hash, None
        chunks = chunk_pdf(pdf_path, self.max_words, self.overlap_words)
        vectors = self.embedder.encode([c.text for c in chunks])
        self.store.add_chunks(chunks, vectors, doc_hash)
        return doc_hash, len(chunks)

    def ask(self, question: str, pdf_paths: List[str], verbose: bool = False) -> RAGResult:
        if self.llm is None:
            raise RuntimeError("No LLM configured.")
        hashes = []
        for p in pdf_paths:
            doc_hash, n = self.index_pdf(p)
            hashes.append(doc_hash)
            if verbose:
                name = os.path.basename(p)
                print(f"[index] {name}: " + (f"{n} chunks indexed" if n else "already indexed, reusing"))

        retrieved = Retriever(self.store, self.embedder, self.top_k).retrieve(question, hashes)
        if not retrieved:
            return RAGResult(question, NOT_FOUND, NOT_FOUND, [], True, [])

        if hasattr(self.llm, "answer"):      # LangChain chain: prompt | Gemini | parser
            raw = self.llm.answer(question, retrieved)
        else:
            raw = self.llm.generate(build_prompt(question, retrieved))
        sources, cited = extract_sources(raw, retrieved)
        clean = _CITATION_STRIP.sub("", raw).strip()
        return RAGResult(question, clean, raw, sources, cited, retrieved)
