"""Shared test helpers: a stub retriever so tests don't need the embedding model or index."""

import pytest

from rag.chunker import Chunk
from rag.retriever import Hit


class StubRetriever:
    def __init__(self, scores: list[float]):
        self.chunks = [
            Chunk(
                chunk_id=f"a{i}#0",
                article_id=f"a{i}",
                title=f"Article {i}",
                url=f"https://docs.github.com/en/a{i}",
                text=f"Passage text number {i}.",
            )
            for i in range(len(scores))
        ]
        self.scores = scores

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(score=s, chunk=c) for s, c in zip(self.scores, self.chunks, strict=True)][:k]


@pytest.fixture
def relevant_retriever():
    return StubRetriever([0.85, 0.80, 0.70])


@pytest.fixture
def irrelevant_retriever():
    return StubRetriever([0.40, 0.35, 0.30])
