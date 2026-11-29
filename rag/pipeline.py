"""The evidence-aware RAG pipeline: retrieve -> check evidence -> generate -> check citations.

The assistant declines in three situations:
  1. low_retrieval_score   the best passage is not similar enough to the question
  2. insufficient_evidence the LLM says the passages don't contain the answer
  3. no_valid_citations    the LLM answered but did not cite any retrieved passage
"""

import re
import time
from dataclasses import dataclass, field

from rag.config import settings
from rag.llm import LLM
from rag.retriever import Hit, Retriever

NO_ANSWER = "NOT_ENOUGH_INFO"
DECLINE_MESSAGE = (
    "I couldn't find enough information in our support articles to answer that. "
    "Please rephrase your question or contact support."
)

SYSTEM_PROMPT = f"""You are a customer support assistant for GitHub.
Answer the user's question using ONLY the numbered passages provided.

Rules:
- Every sentence in your answer must end with a citation like [1] or [2][3], pointing to the passage(s) that support it.
- Use only that plain bracket format for citations, e.g. [2]. No other citation styles.
- Do not use any knowledge that is not in the passages. Do not guess.
- If the passages do not contain the answer, reply with exactly: {NO_ANSWER}
- Be concise: at most 5 sentences, or short numbered steps when describing a procedure."""


@dataclass
class Source:
    id: int
    title: str
    url: str
    snippet: str
    score: float


@dataclass
class Result:
    status: str  # "answered" or "declined"
    answer: str
    reason: str | None = None
    sources: list[Source] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list, repr=False)  # all retrieved passages (used by evaluation)
    top_score: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{i}] (from: {h.chunk.title})\n{h.chunk.text}" for i, h in enumerate(hits, start=1)
    )
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def normalize_citations(answer: str) -> str:
    """Convert other citation styles to [n].

    Some models (e.g. gpt-oss) emit their native style like 【2†L3-L4】, or group numbers like [1, 2].
    """
    answer = re.sub(r"【(\d+)[^】]*】", r"[\1]", answer)
    answer = re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")),
        answer,
    )
    return answer


def extract_citations(answer: str, num_passages: int) -> list[int]:
    """Return the valid passage numbers cited in the answer, in order of first use."""
    seen: list[int] = []
    for n in map(int, re.findall(r"\[(\d+)\]", answer)):
        if 1 <= n <= num_passages and n not in seen:
            seen.append(n)
    return seen


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, min_score: float | None = None):
        self.retriever = retriever
        self.llm = llm
        self.min_score = settings.min_score if min_score is None else min_score

    def answer(self, question: str, top_k: int | None = None) -> Result:
        start = time.perf_counter()

        hits = self.retriever.search(question, top_k or settings.top_k)
        retrieval_ms = (time.perf_counter() - start) * 1000
        top_score = Retriever.best_score(hits)

        def finish(result: Result) -> Result:
            result.hits = hits
            result.top_score = round(top_score, 4)
            result.retrieval_ms = round(retrieval_ms, 1)
            result.total_ms = round((time.perf_counter() - start) * 1000, 1)
            return result

        # Evidence check 1: is anything we retrieved actually relevant?
        if top_score < self.min_score:
            return finish(Result("declined", DECLINE_MESSAGE, reason="low_retrieval_score"))

        gen_start = time.perf_counter()
        raw = normalize_citations(self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits)).strip())
        generation_ms = round((time.perf_counter() - gen_start) * 1000, 1)

        # Evidence check 2: did the model say the passages don't answer it?
        if NO_ANSWER in raw:
            r = Result("declined", DECLINE_MESSAGE, reason="insufficient_evidence")
            r.generation_ms = generation_ms
            return finish(r)

        # Evidence check 3: is the answer grounded in at least one retrieved passage?
        cited = extract_citations(raw, len(hits))
        if not cited:
            r = Result("declined", DECLINE_MESSAGE, reason="no_valid_citations")
            r.generation_ms = generation_ms
            return finish(r)

        sources = [
            Source(
                id=n,
                title=hits[n - 1].chunk.title,
                url=hits[n - 1].chunk.url,
                snippet=_snippet(hits[n - 1].chunk.text),
                score=round(hits[n - 1].score, 4),
            )
            for n in cited
        ]
        r = Result("answered", raw, sources=sources)
        r.generation_ms = generation_ms
        return finish(r)


def _snippet(text: str, max_chars: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "…"
