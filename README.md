# Evidence-Aware Customer Support RAG Assistant

A FastAPI service that answers customer-support questions using retrieval-augmented generation (RAG).
It retrieves relevant passages from public support articles, answers **only** from that evidence with
source links, and **declines** when the retrieved passages don't support an answer.

> 🚧 Work in progress — built phase by phase.

## Tech stack
- **API:** FastAPI
- **Embeddings:** `BAAI/bge-small-en-v1.5` via fastembed (runs locally on CPU)
- **Vector search:** FAISS
- **LLM:** `openai/gpt-oss-120b` on Groq (free tier), via the OpenAI-compatible API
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
python -m scripts.build_index --size 150 --overlap 25

# 3. Run the API (docs at http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload
```

### Example
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I add an SSH key to my GitHub account?"}'
```

## How "evidence-aware" works
| Check | When it declines | Reason code |
|---|---|---|
| 1. Retrieval score | Best passage's cosine similarity < `MIN_SCORE` (LLM is never called) | `low_retrieval_score` |
| 2. LLM judgement | Model replies `NOT_ENOUGH_INFO` because passages don't contain the answer | `insufficient_evidence` |
| 3. Citation check | Answer doesn't cite any retrieved passage `[n]` | `no_valid_citations` |

## Evaluation
A labeled set of **64 questions**: 44 answerable, each with the article(s) that contain the answer,
and 20 unanswerable (8 off-topic, 8 near-domain, 4 asking for details the docs don't have).
See [eval/README.md](eval/README.md) for how it was built and how each metric is defined.

Two chunk sizes were compared with the same embeddings, top-k = 5 and `MIN_SCORE` = 0.70.
"Citation support" is graded by a second LLM from a different model family (`qwen3.8-27b`),
which checks every answer against only the passages it cites.

| Metric | 150-word chunks | 400-word chunks |
|---|---|---|
| Top-5 retrieval hit rate | 93.2% | 93.2% |
| Top-1 retrieval hit rate | 84.1% | 84.1% |
| Citation support rate (answered Qs) | **87.8%** | 83.3% |
| Answer rate on answerable Qs | 93.2% | 95.5% |
| Decline rate on unanswerable Qs | 100% | 100% |
| LLM calls saved by retrieval gate | 20.3% | 19.0%* |
| Latency p50 / p95 (ms) | **730 / 1,231** | 824 / 1,469* |

\* The 400-word run has 58 of 64 questions so far; the last 6 unanswerable ones are waiting on Groq's daily free-tier limit.
All 44 answerable questions are done, so the retrieval, citation and answer-rate figures are final.

**Choice: 150-word chunks and `MIN_SCORE` = 0.70** (the defaults in `rag/config.py`).
- Retrieval is the same at both sizes. Smaller chunks give the model less unrelated text, so more answers
  stay within their citations and generation is faster. The cost is a slightly lower answer rate (one more false decline).
- Threshold sweep: going from 0.60 to 0.70 stops about 20% of questions before the LLM is called and loses
  no answerable question. At 0.80 the answer rate falls to about 75%.
- The LLM's own `NOT_ENOUGH_INFO` check declined every unanswerable question that passed the gate.
  So the retrieval gate mainly saves cost and latency; it isn't the only safeguard.

**Limitations**
- The threshold was tuned on the same 64 questions it is reported on, so real-world numbers will be somewhat lower.
- 64 questions is a small set: one question is worth about 2.3 points on the answerable metrics.
- The LLM judge is sometimes very strict. For example, it marks an answer down for adding "commit the changes".
  Its verdicts are an estimate, not ground truth.
- Latency is measured on Groq's free tier and excludes rate-limit waits.

Full report: [eval/results/compare.md](eval/results/compare.md). To reproduce:
```bash
python -m scripts.build_index --size 400 --overlap 50   # the second index for the comparison
python -m eval.run_eval      # calls Groq; resumable if the free-tier limit stops it
python -m eval.report        # no API calls; add --threshold 0.6 to simulate other values
```

## Docker
```bash
docker build -t rag-assistant .
docker run -p 8000:8000 --env-file .env rag-assistant   # the key is passed at runtime, never baked into the image
```
The image contains the embedding model and the prebuilt 150-word index (`index/chunk_150/`, committed to the repo),
so it starts in a few seconds and needs internet only for the Groq calls.

## CI/CD
- **Every pull request** ([ci.yml](.github/workflows/ci.yml)): ruff, then pytest. The tests cover unit, API
  (with a fake LLM) and retrieval regression on the real index: top-5 hit rate must stay at least 90%.
  Then the Docker image is built and smoke-tested. No secrets are needed.

## Tests
```bash
pytest          # uses a fake LLM + stub retriever: no API key or network needed
ruff check .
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
