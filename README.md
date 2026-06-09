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
