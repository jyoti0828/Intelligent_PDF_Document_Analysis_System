"""PDF text extraction (PyMuPDF) and page-aware chunking.

Chunks never cross a page boundary, so every chunk maps to exactly one page
number. That is what makes "report.pdf, page 5" citations trustworthy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import fitz  # PyMuPDF (same import style as round_1a / round_1b)

DEFAULT_MAX_WORDS = 200      # ~270 tokens: safely inside MiniLM's input limit
DEFAULT_OVERLAP_WORDS = 40   # carried over between neighbouring chunks
MIN_CHUNK_WORDS = 8          # drops page numbers, stray headers, etc.


@dataclass
class Chunk:
    text: str
    document: str      # PDF file name
    page: int          # 1-based page number
    chunk_index: int   # running index within the document


class NoTextError(RuntimeError):
    """Raised when a PDF has no extractable text (e.g. a scanned PDF)."""


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")                # soft hyphens
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # re-join "inter-\nnational"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages(pdf_path: str) -> List[Tuple[int, List[str]]]:
    """Return [(page_number, [paragraph, ...]), ...] using PyMuPDF text blocks."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for idx, page in enumerate(doc):
            paragraphs = []
            for block in page.get_text("blocks", sort=True):
                # block = (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
                if len(block) >= 7 and block[6] != 0:
                    continue
                para = _clean(block[4])
                if para:
                    paragraphs.append(para)
            pages.append((idx + 1, paragraphs))
    return pages


_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(\[])')


def _units(paragraphs: List[str], max_words: int) -> List[str]:
    """Break paragraphs into sentence-sized units; hard-split any giant sentence."""
    units: List[str] = []
    for para in paragraphs:
        for sent in _SENTENCE_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            if len(words) <= max_words:
                units.append(sent)
            else:
                for i in range(0, len(words), max_words):
                    units.append(" ".join(words[i:i + max_words]))
    return units


def chunk_units(units: List[str], max_words: int, overlap_words: int) -> List[str]:
    """Greedily pack units into chunks of <= max_words, with sentence-level overlap."""
    chunks: List[str] = []
    current: List[str] = []
    count = 0

    def flush():
        if current:
            chunks.append(" ".join(current))

    for unit in units:
        n = len(unit.split())
        if current and count + n > max_words:
            flush()
            # carry a tail of the previous chunk over as overlap
            tail: List[str] = []
            tail_words = 0
            for u in reversed(current):
                w = len(u.split())
                if tail_words + w > overlap_words:
                    break
                tail.insert(0, u)
                tail_words += w
            if len(tail) >= len(current):   # guarantee forward progress
                tail, tail_words = [], 0
            current, count = tail, tail_words
        current.append(unit)
        count += n
    flush()
    return chunks


def chunk_pdf(
    pdf_path: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> List[Chunk]:
    name = pdf_path.replace("\\", "/").rsplit("/", 1)[-1]
    chunks: List[Chunk] = []
    seen = set()
    for page_no, paragraphs in extract_pages(pdf_path):
        for text in chunk_units(_units(paragraphs, max_words), max_words, overlap_words):
            if len(text.split()) < MIN_CHUNK_WORDS or text in seen:
                continue
            seen.add(text)
            chunks.append(Chunk(text=text, document=name, page=page_no, chunk_index=len(chunks)))
    if not chunks:
        raise NoTextError(
            f"No extractable text found in '{name}'. It may be a scanned PDF "
            "(OCR is not supported)."
        )
    return chunks
