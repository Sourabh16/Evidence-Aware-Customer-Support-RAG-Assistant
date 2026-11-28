# Evidence-Aware Customer Support RAG Assistant

A FastAPI service that answers customer-support questions using retrieval-augmented generation (RAG).
It retrieves relevant passages from public support articles, answers **only** from that evidence with
source links, and **declines** when the retrieved passages don't support an answer.

> 🚧 Work in progress — built phase by phase.

## Tech stack
- **API:** FastAPI
- **Embeddings:** `BAAI/bge-small-en-v1.5` via fastembed (runs locally on CPU)
- **Vector search:** FAISS
- **LLM:** Llama 3.3 70B on Groq (free tier), via the OpenAI-compatible API
- **Knowledge base:** GitHub Docs — Authentication, Billing, Account & profile (209 articles)

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then add your GROQ_API_KEY

# 1. Get the data (raw docs -> cleaned articles)
./scripts/fetch_corpus.sh
python -m rag.ingest

# 2. Build the vector index (chunk size in words)
python -m scripts.build_index --size 400 --overlap 50
```

## Project structure
```
rag/        config, ingestion, chunking, embeddings, retrieval
scripts/    data download + index building
app/        FastAPI service
eval/       labeled questions + evaluation scripts
tests/      unit, retrieval and API tests
```

## Data attribution
Support articles come from [GitHub Docs](https://github.com/github/docs), licensed under CC BY 4.0.
