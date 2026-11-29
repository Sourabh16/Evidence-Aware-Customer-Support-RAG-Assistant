FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app

# Run as a non-root user
RUN useradd --create-home --uid 1000 appuser && mkdir -p /opt/fastembed && chown appuser /opt/fastembed

COPY requirements.txt .
RUN pip install -r requirements.txt

USER appuser

# Download the embedding model at build time: containers start fast and need no internet for embeddings
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

# Application code and the prebuilt vector index (150-word chunks, the eval winner)
COPY --chown=appuser rag/ rag/
COPY --chown=appuser app/ app/
COPY --chown=appuser index/chunk_150/ index/chunk_150/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# GROQ_API_KEY is passed at runtime (docker run --env-file .env), never baked into the image
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
