FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    poppler-utils \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install base dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install RAG dependencies
COPY rag/requirements.txt /tmp/rag-requirements.txt
RUN pip install --no-cache-dir -r /tmp/rag-requirements.txt

# Install LangChain dependencies
COPY rag/requirements-langchain.txt /tmp/rag-langchain-requirements.txt
RUN pip install --no-cache-dir -r /tmp/rag-langchain-requirements.txt

# Copy project
COPY . .

# Default: Round 1A
CMD ["python", "round_1a/extract_outline.py", "--input", "/app/input", "--output", "/app/output"]