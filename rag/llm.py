"""LLM clients.

Groq offers an OpenAI-compatible API, so we use the `openai` package with Groq's base URL.
Switching to another OpenAI-compatible provider (e.g. Gemini) only needs a different
LLM_BASE_URL, LLM_MODEL and key in .env.
"""

from typing import Protocol

from openai import OpenAI

from rag.config import settings


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class GroqLLM:
    def __init__(self, model: str | None = None, max_retries: int = 2) -> None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
        self.model = model or settings.llm_model
        self.client = OpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=max_retries,
        )

    def complete(self, system: str, user: str) -> str:
        extra = {}
        if "gpt-oss" in self.model:
            extra["reasoning_effort"] = settings.llm_reasoning_effort
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,  # deterministic, factual answers
            max_tokens=settings.llm_max_tokens,
            **extra,
        )
        return response.choices[0].message.content or ""


class FakeLLM:
    """Returns a fixed reply. Used in tests so they run without an API key or network."""

    def __init__(self, reply: str = "Go to Settings and click Save [1]."):
        self.reply = reply
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply
