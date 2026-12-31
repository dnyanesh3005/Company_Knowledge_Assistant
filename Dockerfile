# ---- Base ----
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf_cache

# System deps (curl for healthchecks, libmagic/poppler/tesseract for document ingestion)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates libmagic1 poppler-utils tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only requirements first (better layer caching)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements.txt

# Pre-cache default HuggingFace embedding model outside /app (not shadowed by volume mount)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy project files 
COPY app/ /app/app/
COPY data/ /app/data/

# Expose FastAPI port
EXPOSE 8000

# Default command: serve API
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]