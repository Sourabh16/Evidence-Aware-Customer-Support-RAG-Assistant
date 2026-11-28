import pytest
from fastapi.testclient import TestClient

from app.main import app
from rag.llm import FakeLLM
from rag.pipeline import RAGPipeline
from tests.conftest import StubRetriever


@pytest.fixture
def client():
    app.state.pipeline = RAGPipeline(StubRetriever([0.9, 0.8]), FakeLLM("Do this [1]."), min_score=0.6)
    with TestClient(app) as c:
        yield c
    del app.state.pipeline


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] == 2


def test_ask_answered_response_shape(client):
    r = client.post("/ask", json={"question": "How do I reset my password?"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    assert body["sources"][0]["url"].startswith("https://docs.github.com/")
    assert set(body["latency"]) == {"retrieval_ms", "generation_ms", "total_ms"}


def test_ask_declined(client):
    app.state.pipeline.retriever = StubRetriever([0.2])
    body = client.post("/ask", json={"question": "What is the weather today?"}).json()
    assert body["status"] == "declined"
    assert body["reason"] == "low_retrieval_score"
    assert body["sources"] == []


@pytest.mark.parametrize("payload", [{}, {"question": "hi"}, {"question": "valid question", "top_k": 50}])
def test_ask_rejects_invalid_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_search_returns_hits(client):
    hits = client.post("/search", json={"question": "anything"}).json()
    assert len(hits) == 2 and hits[0]["score"] == 0.9
