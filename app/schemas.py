"""Request and response models for the API (FastAPI validates and documents these)."""

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["How do I add an SSH key to my account?"])
    top_k: int | None = Field(None, ge=1, le=10, description="Number of passages to retrieve (default 5)")


class SourceOut(BaseModel):
    id: int = Field(..., description="Matches the [n] citation in the answer")
    title: str
    url: str
    snippet: str
    score: float


class Latency(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class AskResponse(BaseModel):
    status: Literal["answered", "declined"]
    answer: str
    reason: str | None = Field(None, description="Why the question was declined")
    sources: list[SourceOut]
    top_score: float
    latency: Latency


class SearchHit(BaseModel):
    score: float
    title: str
    url: str
    text: str


class HealthResponse(BaseModel):
    status: str
    index: str
    chunks: int
    llm_model: str
