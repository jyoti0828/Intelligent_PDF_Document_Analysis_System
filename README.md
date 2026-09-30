# Intelligent PDF Document Analysis System

A unified solution for the **Adobe Hackathon 2025**, combining both rounds of the PDF intelligence challenge into a single cohesive system.

---

## 📦 Project Structure

```
Intelligent_PDF_Document_Analysis_System/
├── run.py                  # Unified entry point
├── Dockerfile              # Single Docker image for both modes
├── requirements.txt        # Combined dependencies
├── input.json              # Persona + job definition (Round 1B)
│
├── round_1a/               # Round 1A: PDF Outline Extractor
│   ├── extract_outline.py
│   └── requirements.txt
│
├── round_1b/               # Round 1B: Persona-Driven Intelligence
│   ├── main.py
│   └── requirements.txt
│
├── rag/                    # RAG mode: question answering over PDFs
│   ├── chunking.py         # PyMuPDF extraction + page-aware chunking
│   ├── embeddings.py       # Sentence-Transformers embedder
│   ├── vector_store.py     # ChromaDB (persistent)
│   ├── retriever.py        # top-k retrieval
│   ├── prompt.py           # grounded prompt template
│   ├── llm.py              # Ollama / Gemini / OpenAI backends
│   ├── pipeline.py         # index -> retrieve -> generate -> sources
│   └── cli.py              # `--mode rag` front end
├── tests/test_rag.py       # offline tests (no model / API needed)
│
├── input/                  # Input PDFs for Round 1A
├── input_pdfs/             # Input PDFs for Round 1B
└── output/                 # Output JSONs
```

---

## 🔹 Round 1A — PDF Hierarchical Outline Extractor

### Overview

Transforms PDFs into clean, structured outlines by extracting the **title** and **hierarchical headings (H1, H2, H3)**.

Uses a hybrid rule-based method combining typography, layout features, and language cues — no models, no OCR, fully offline.

### Key Features

- Title extraction
- H1 / H2 / H3 heading detection (font size + boldness + indentation + position)
- Multilingual support (Japanese, Arabic, German, Cyrillic)
- Noise removal: filters footers, URLs, bullets, page numbers
- Processes 50-page PDFs in under 10 seconds on CPU

### Output Format

```json
{
  "title": "Document Title",
  "outline": [
    { "level": "H1", "text": "Main Section", "page": 1 },
    { "level": "H2", "text": "Subsection", "page": 2 },
    { "level": "H3", "text": "Detail", "page": 3 }
  ]
}
```

---

## 🔹 Round 1B — Persona-Driven Document Intelligence

### Overview

Acts as an intelligent document analyst: given a **persona** and a **job-to-be-done**, it extracts and ranks the most relevant sections from a collection of PDFs using semantic similarity.

### Key Features

- Embedding-based relevance ranking via `multi-qa-MiniLM-L6-cos-v1`
- Works across domains: academic papers, textbooks, business reports
- Outputs ranked sections + contextual sub-section snippets
- Processes 3–5 PDFs in under 60 seconds on CPU

### Input Format (`input.json`)

```json
{
  "documents": [
    { "filename": "doc1.pdf" },
    { "filename": "doc2.pdf" }
  ],
  "persona": {
    "role": "Investment Analyst"
  },
  "job_to_be_done": {
    "task": "Analyze R&D trends from annual reports"
  }
}
```

### Output Format

```json
{
  "metadata": {
    "input_documents": ["doc1.pdf", "doc2.pdf"],
    "persona": "Investment Analyst",
    "job_to_be_done": "Analyze R&D trends from annual reports",
    "processing_timestamp": "2025-06-01T12:00:00"
  },
  "extracted_sections": [
    {
      "document": "doc1.pdf",
      "section_title": "R&D Expenditure Overview",
      "importance_rank": 1,
      "page_number": 5
    }
  ],
  "subsection_analysis": [
    {
      "document": "doc1.pdf",
      "refined_text": "The company increased R&D spend by 18% YoY...",
      "page_number": 5
    }
  ]
}
```

---

## 🚀 Usage

### Option 1: Run directly with Python

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Round 1A — Extract PDF outline:**
```bash
python run.py --mode outline --input ./input --output ./output
# Optional: add --debug for verbose output
```

**Round 1B — Persona-driven analysis:**
```bash
python run.py --mode persona \
  --input_json ./input.json \
  --input_dir ./input_pdfs \
  --output ./output/output.json
```

---

### Option 2: Run via Docker

**Build:**
```bash
docker build --platform linux/amd64 -t pdf-analysis-system .
```

**Round 1A:**
```bash
docker run --rm \
  -v $(pwd)/input:/app/input \
  -v $(pwd)/output:/app/output \
  --network none \
  pdf-analysis-system
```

**Round 1B:**
```bash
docker run --rm \
  -v $(pwd)/input.json:/app/input.json \
  -v $(pwd)/input_pdfs:/app/input_pdfs \
  -v $(pwd)/output:/app/output \
  --network none \
  pdf-analysis-system \
  python round_1b/main.py \
    --input_json /app/input.json \
    --input_dir /app/input_pdfs \
    --output /app/output/output.json
```

---

## ⚙️ Constraints Met

| Constraint | Round 1A | Round 1B |
|---|---|---|
| Offline (no internet) | ✅ | ✅ |
| CPU only | ✅ | ✅ |
| AMD64 compatible | ✅ | ✅ |
| Model size ≤ 1GB | ✅ (no model) | ✅ (~90MB) |
| Processing time | ≤10s / 50 pages | ≤60s / 3–5 PDFs |
| Docker ready | ✅ | ✅ |

---

## 🛠️ Tech Stack

- Python 3.9
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF parsing
- [sentence-transformers](https://www.sbert.net/) — semantic embeddings (Round 1B only)
- Docker

---

## 🔹 RAG Mode — Ask Questions, Get Answers with Sources

### Overview

Extends the semantic-search core into a Retrieval-Augmented Generation (RAG) application: ask a natural-language question about one or more PDFs and get an LLM-written answer that is grounded in the documents and cites the pages it used.

```
PDF(s) → PyMuPDF → Chunking → Sentence Transformers → ChromaDB
                                                          │
                      Question → Retriever (top-k) ◄──────┘
                                     │
                              Prompt template
                                     │
                          LLM (Gemini via LangChain / Ollama / OpenAI)
                                     │
                              Answer + Sources
```

### Usage

```bash
pip install -r requirements.txt

python run.py --mode rag \
    --pdf ./input_pdfs/report.pdf \
    --question "What were the company's major R&D investments?"
```

Example output:

```
Answer:
The company increased R&D investment primarily in ...

Sources:
- report.pdf, page 5
- report.pdf, page 12
```

Useful options: `--pdf a.pdf b.pdf` or `--pdf_dir ./input_pdfs` (several documents), `--top_k 4`, `--show_context` (print retrieved chunks), `--output answer.json` (save answer, sources and chunks), `--persist_dir .rag_index`.

### Choosing an LLM

| Provider | How to enable | Default model |
|---|---|---|
| Gemini (plain HTTP) | `export GEMINI_API_KEY=...` | `gemini-flash-latest` |
| Gemini via LangChain | `export GEMINI_API_KEY=...`, `pip install -r rag/requirements-langchain.txt`, `--provider langchain-gemini` | `gemini-flash-latest` |
| OpenAI | `export OPENAI_API_KEY=...` | `gpt-4o-mini` |
| Ollama (local, free) | run `ollama serve` and `ollama pull llama3.2` | `llama3.2` |

The provider is auto-detected from the API keys (Ollama if none are set); force one with `--provider`. `langchain-gemini` runs `ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser`; retrieval stays in our own retriever so sources can be mapped back to pages. **LangChain needs Python 3.10+**, while the existing Dockerfile uses Python 3.9, so its packages are kept out of the root `requirements.txt` (use the plain `gemini` provider in that image, or bump the base image). Model names change often, so override the default with `--llm_model <name>` or `RAG_LLM_MODEL` if a provider rejects it. Ollama on another host: set `OLLAMA_HOST`.

### Design notes

- **Page-aware chunking:** ~200-word chunks packed from sentences, with ~40 words of overlap. Chunks never cross page boundaries, so every source citation is an exact page.
- **Persistent index:** embeddings are stored in ChromaDB under `.rag_index/`. A PDF is re-indexed only if its content or the chunking/embedding settings change.
- **Grounded prompt:** the LLM is told to use only the retrieved excerpts, cite them as `[n]`, and say "The information is not available in the documents." otherwise. The prompt states it explicitly: *Answer only using the provided context. If the answer is not present, say that the information is not available in the documents.* Sources shown are the pages the model actually cited (falling back to all retrieved pages if it cited none).
- **Same embedding model as Round 1B** (`multi-qa-MiniLM-L6-cos-v1`).

### Limitations

- Scanned/image-only PDFs are not supported (no OCR); they fail with a clear error.
- Tables and multi-column layouts may chunk imperfectly.
- Sources are page-level, not sentence-level.
- RAG mode needs network access for Gemini/OpenAI (or a reachable Ollama server), so it is **not** covered by the offline `--network none` hackathon constraints above. With Docker, run it without `--network none`, e.g.:
  `docker run --rm -e GEMINI_API_KEY -v $(pwd)/input_pdfs:/app/input_pdfs pdf-analysis-system python run.py --mode rag --pdf /app/input_pdfs/report.pdf -q "..."`

### Verifying answer quality (run on your machine)

`tests/verify_rag.py` asks 5 questions whose answers were read directly from the challenge PDF, plus 3 questions that are *not* in it, and checks: retrieved chunk relevant, answer correct, source page correct, and no made-up answer for the missing facts.

```bash
export GEMINI_API_KEY=...
python tests/verify_rag.py --provider langchain-gemini   # full check
python tests/verify_rag.py --retrieval_only              # retrieval only, no API key needed
```

### Tests

```bash
pip install pytest
python -m pytest tests/test_rag.py -q
```
The tests use a fake embedder and a fake LLM, so they run offline without downloading any model.
