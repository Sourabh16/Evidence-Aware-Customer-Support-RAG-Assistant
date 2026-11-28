"""FastAPI app. Run locally with:  uvicorn app.main:app --reload"""

from contextlib import asynccontextmanager

import openai
from fastapi import FastAPI, HTTPException, Request

from app.schemas import AskRequest, AskResponse, HealthResponse, Latency, SearchHit, SourceOut
from rag.config import settings
from rag.llm import GroqLLM
from rag.pipeline import RAGPipeline
from rag.retriever import Retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the index and LLM client once at startup, not on every request.
    # Tests can set app.state.pipeline beforehand to inject a fake LLM.
    if not hasattr(app.state, "pipeline"):
        app.state.pipeline = RAGPipeline(Retriever(settings.index_dir), GroqLLM())
    yield


app = FastAPI(
    title="Evidence-Aware Customer Support RAG Assistant",
    description="Answers support questions from GitHub Docs with citations, and declines when evidence is missing.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    pipeline = get_pipeline(request)
    return HealthResponse(
        status="ok",
        index=settings.index_dir.name,
        chunks=len(pipeline.retriever.chunks),
        llm_model=settings.llm_model,
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request):
    try:
        result = get_pipeline(request).answer(body.question, body.top_k)
    except openai.RateLimitError:
        raise HTTPException(status_code=429, detail="LLM rate limit reached, please retry shortly.")
    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e.__class__.__name__}")

    return AskResponse(
        status=result.status,
        answer=result.answer,
        reason=result.reason,
        sources=[SourceOut(**vars(s)) for s in result.sources],
        top_score=result.top_score,
        latency=Latency(
            retrieval_ms=result.retrieval_ms,
            generation_ms=result.generation_ms,
            total_ms=result.total_ms,
        ),
    )


@app.post("/search", response_model=list[SearchHit])
def search(body: AskRequest, request: Request):
    """Retrieval only (no LLM). Handy for debugging what the assistant 'sees'."""
    hits = get_pipeline(request).retriever.search(body.question, body.top_k or settings.top_k)
    return [SearchHit(score=round(h.score, 4), title=h.chunk.title, url=h.chunk.url, text=h.chunk.text) for h in hits]
