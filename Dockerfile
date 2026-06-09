FROM python:3.9-slim

WORKDIR /app

# System dependencies (needed for PyMuPDF and sentence-transformers)
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    poppler-utils \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Default: run Round 1A outline extraction
# Override CMD to run Round 1B persona analysis
CMD ["python", "round_1a/extract_outline.py", "--input", "/app/input", "--output", "/app/output"]
