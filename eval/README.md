# Evaluation

## Dataset — `questions.jsonl` (64 questions)

| Type | Count | Description |
|---|---|---|
| Answerable | 44 | Real-user phrasings (not copied titles) across Authentication, Billing, Account & profile. Each has one or more `gold_urls` (the article(s) that contain the answer) and a short `answer_hint`. |
| Unanswerable — `off_topic` | 8 | Clearly outside GitHub support (Instagram, recipes, flights…). |
| Unanswerable — `near_domain` | 8 | GitHub questions whose answers are **not** in the indexed sections (merge conflicts, GitHub Pages, Actions workflows…). The hardest case: retrieval finds related-looking passages. |
| Unanswerable — `unsupported_detail` | 4 | Specific facts the docs don't contain (support phone number, price in INR, CEO…). |

How it was built: questions were drafted from the article contents, every gold URL was validated
against the corpus, and unanswerable questions were checked with keyword searches to make sure
the corpus doesn't contain the answer. Labels were **not** adjusted to match retrieval results.

## Metrics

| Metric | Definition |
|---|---|
| Top-5 hit rate | % of answerable questions where a gold article is among the top-5 retrieved chunks |
| Top-1 hit rate / MRR | How high the first gold chunk is ranked |
| Citation support rate | % of returned answers whose claims are all supported by the passages they cite, graded by an LLM judge (`qwen/qwen3.8-27b`, a different model family from the generator to reduce self-grading bias) |
| Answer rate / decline rate | % of answerable questions answered; % of unanswerable questions declined |
| Latency p50 / p95 | End-to-end time per question, excluding time spent waiting on rate limits |

## How to run

```bash
python -m eval.run_eval          # ~40 min on Groq's free tier; resumable if interrupted
python -m eval.report            # builds results/compare.md (no API calls)
python -m eval.report --threshold 0.65   # what-if for a different MIN_SCORE
```

The eval calls the LLM for every question (retrieval gate disabled) and records the top
retrieval score, so any `MIN_SCORE` threshold can be simulated afterwards without new API calls.
