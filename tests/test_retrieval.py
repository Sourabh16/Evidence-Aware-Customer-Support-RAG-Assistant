"""Retrieval regression tests on the real index and the labeled questions.

They use the local embedding model only (no LLM, no API key), so they run in CI on every PR
and fail if a change to chunking, embeddings or retrieval makes search noticeably worse.
"""

import json

import pytest

from eval.metrics import first_gold_rank
from rag.config import settings
from rag.retriever import Retriever

QUESTIONS = settings.articles_path.parent.parent / "eval" / "questions.jsonl"


@pytest.fixture(scope="module")
def retriever():
    if not (settings.index_dir / "faiss.index").exists():
        pytest.skip(f"no index at {settings.index_dir}")
    return Retriever(settings.index_dir)


@pytest.fixture(scope="module")
def questions():
    return [json.loads(line) for line in QUESTIONS.open()]


def test_top5_hit_rate(retriever, questions):
    answerable = [q for q in questions if q["answerable"]]
    hits = 0
    for q in answerable:
        urls = [h.chunk.url for h in retriever.search(q["question"], k=5)]
        hits += first_gold_rank(urls, q["gold_urls"]) is not None
    hit_rate = hits / len(answerable)
    assert hit_rate >= 0.90, f"top-5 hit rate dropped to {hit_rate:.1%} (eval baseline: 93.2%)"


def test_answerable_questions_pass_the_evidence_gate(retriever, questions):
    answerable = [q for q in questions if q["answerable"]]
    passed = sum(Retriever.best_score(retriever.search(q["question"], k=5)) >= settings.min_score for q in answerable)
    assert passed / len(answerable) >= 0.95


def test_off_topic_questions_are_mostly_gated(retriever, questions):
    off_topic = [q for q in questions if q["category"] == "off_topic"]
    gated = sum(Retriever.best_score(retriever.search(q["question"], k=5)) < settings.min_score for q in off_topic)
    assert gated >= 6, f"only {gated}/{len(off_topic)} off-topic questions fall below MIN_SCORE"
