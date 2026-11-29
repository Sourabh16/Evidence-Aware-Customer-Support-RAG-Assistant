"""Central settings. Values can be overridden with environment variables or a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM (Groq exposes an OpenAI-compatible API, so the `openai` client works with it)
    groq_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_reasoning_effort: str = "low"  # only sent to reasoning models (gpt-oss); keeps latency low
    llm_max_tokens: int = 800  # includes reasoning tokens; Groq also counts it toward the tokens-per-minute limit
    judge_model: str = "qwen/qwen3.8-27b"  # evaluation only: a different model family grades the answers
    llm_timeout_s: float = 30.0

    # Embeddings (runs locally, no API key needed)
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # Chunking (sizes are in words). 150 won the eval vs 400: better-grounded answers, lower latency.
    chunk_size: int = 150
    chunk_overlap: int = 25

    # Retrieval
    top_k: int = 5
    # Evidence gate: decline without calling the LLM if the best chunk scores below this.
    # 0.70 skipped ~20% of LLM calls in the eval with no drop in answer rate (see eval/results/compare.md).
    min_score: float = 0.70

    # Paths
    articles_path: Path = ROOT / "data" / "articles.jsonl"
    index_root: Path = ROOT / "index"

    @property
    def index_dir(self) -> Path:
        return self.index_root / f"chunk_{self.chunk_size}"


settings = Settings()
