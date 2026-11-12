# Intelligent PDF Document Analysis System

A unified solution for the **Adobe Hackathon 2025**, combining both rounds of the PDF intelligence challenge into a single cohesive system.

The system provides two PDF analysis capabilities:

- **Round 1A:** PDF Hierarchical Outline Extractor
- **Round 1B:** Persona-Driven Document Intelligence

---

## 📦 Project Structure

```text
Intelligent_PDF_Document_Analysis_System/
│
├── run.py                  # Unified entry point
├── Dockerfile              # Docker configuration
├── requirements.txt        # Project dependencies
├── input.json              # Persona and job definition (Round 1B)
│
├── round_1a/               # Round 1A: PDF Outline Extractor
│   ├── extract_outline.py
│   └── requirements.txt
│
├── round_1b/               # Round 1B: Persona-Driven Intelligence
│   ├── main.py
│   └── requirements.txt
│
├── assets/                 # README screenshots
│   ├── round-1a-output.png
│   └── round-1b-output.png
│
├── input/                  # Input PDFs for Round 1A
├── input_pdfs/             # Input PDFs for Round 1B
└── output/                 # Generated JSON outputs
```

---

## 🔹 Round 1A — PDF Hierarchical Outline Extractor

### Overview

Transforms PDF documents into structured outlines by extracting the document title and hierarchical headings (H1, H2, H3).

Uses a hybrid rule-based approach combining typography, layout features, and language cues without requiring machine learning models or OCR.

### Key Features

- Title extraction
- H1, H2, and H3 heading detection
- Font size, boldness, indentation, and position analysis
- Multilingual support (Japanese, Arabic, German, Cyrillic)
- Noise removal, including footers, URLs, bullets, and page numbers
- CPU-based PDF processing

### Output Format

```json
{
  "title": "Document Title",
  "outline": [
    {
      "level": "H1",
      "text": "Main Section",
      "page": 1
    },
    {
      "level": "H2",
      "text": "Subsection",
      "page": 2
    },
    {
      "level": "H3",
      "text": "Detail",
      "page": 3
    }
  ]
}
```

### Round 1A – Sample Output

![Round 1A Output](assets/round-1a-output.png)

---

## 🔹 Round 1B — Persona-Driven Document Intelligence

### Overview

Acts as an intelligent document analyst. Given a persona and a job-to-be-done, the system extracts and ranks the most relevant sections from a collection of PDF documents using semantic similarity.

### Key Features

- Embedding-based relevance ranking using `multi-qa-MiniLM-L6-cos-v1`
- Supports multiple PDF documents
- Works across domains such as academic papers, textbooks, and business reports
- Generates ranked sections and contextual subsection analysis

### Input Format (`input.json`)

```json
{
  "documents": [
    {
      "filename": "doc1.pdf"
    },
    {
      "filename": "doc2.pdf"
    }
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

### Round 1B – Sample Output

![Round 1B Output](assets/round-1b-output.png)

---

## 🚀 Usage

### Prerequisites

- Python 3.11
- pip
- Docker (optional)

### Option 1: Run Directly with Python

**1. Clone the repository**

```bash
git clone https://github.com/jyoti0828/Intelligent_PDF_Document_Analysis_System.git

cd Intelligent_PDF_Document_Analysis_System
```

**2. Create and activate a virtual environment**

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Round 1A — Extract PDF outlines**

Place PDF documents inside the `input/` directory.

```bash
python run.py --mode outline --input ./input --output ./output
```

Optional debug mode:

```bash
python run.py --mode outline --input ./input --output ./output --debug
```

**5. Round 1B — Persona-driven document analysis**

Place PDF documents inside `input_pdfs/`.

Configure `input.json` with the persona, job-to-be-done, and document filenames.

Run:

```bash
python run.py --mode persona --input_json ./input.json --input_dir ./input_pdfs --output ./output/output.json
```

The generated analysis will be saved to the specified output JSON file.

---

### Option 2: Run Using Docker

**1. Build the Docker image**

```bash
docker build --platform linux/amd64 -t pdf-analysis-system .
```

**2. Round 1A — PDF outline extraction**

```bash
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  --network none \
  pdf-analysis-system
```

**3. Round 1B — Persona-driven analysis**

```bash
docker run --rm \
  -v "$(pwd)/input.json:/app/input.json" \
  -v "$(pwd)/input_pdfs:/app/input_pdfs" \
  -v "$(pwd)/output:/app/output" \
  pdf-analysis-system \
  python run.py \
  --mode persona \
  --input_json /app/input.json \
  --input_dir /app/input_pdfs \
  --output /app/output/output.json
```

---

## ⚙️ Constraints

| Constraint             | Round 1A     | Round 1B                    |
| ---------------------- | ------------ | --------------------------- |
| Offline execution      | Yes          | Requires model availability |
| CPU execution          | Yes          | Yes                         |
| AMD64 compatibility    | Yes          | Yes                         |
| Machine learning model | Not required | `multi-qa-MiniLM-L6-cos-v1` |
| Docker support         | Yes          | Yes                         |

---

## 🛠️ Tech Stack

- **Python 3.11** — Primary programming language
- **PyMuPDF** — PDF parsing and text extraction
- **Sentence Transformers** — Semantic embeddings for Round 1B
- **Docker** — Containerization and deployment

---

## 📌 Notes

- Round 1A uses rule-based PDF outline extraction.
- Round 1B uses semantic similarity to identify relevant document sections.
- Input PDFs should be placed in their respective input directories.
- Generated JSON files are stored in the `output/` directory.
- Round 1B requires the embedding model to be available locally when running without internet access.
- Docker execution uses the dependencies specified in the root `requirements.txt`.

---

## 👩‍💻 Author

**Jyoti Patra**

GitHub: [@jyoti0828](https://github.com/jyoti0828)
