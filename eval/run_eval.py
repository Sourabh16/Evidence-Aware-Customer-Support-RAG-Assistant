"""Run every labeled question through the pipeline for each chunk size and save raw results.

    python -m eval.run_eval                     # both chunk sizes, all questions
    python -m eval.run_eval --sizes 150 --limit 5

Results are appended to eval/results/raw_chunk_<size>.jsonl one question at a time,
so if Groq's rate limit stops the run you can simply re-run it to continue.
Then build the report with:  python -m eval.report
"""

import argparse
import json
import re
import time
from pathlib import Path

import openai

from rag.config import settings
from rag.llm import GroqLLM
from rag.pipeline import RAGPipeline
from rag.retriever import Retriever

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS = EVAL_DIR / "results"

JUDGE_SYSTEM = "You are a strict fact-checker for a customer-support assistant."
JUDGE_PROMPT = """Below are numbered source passages and an answer that cites them with [n].

{passages}

Answer:
{answer}

Is every factual claim in the answer supported by the passage(s) it cites?
Ignore wording and formatting; only check whether the facts are backed by the cited passages.
Reply with JSON only: {{"supported": true or false, "explanation": "<one short sentence>"}}"""


class DailyLimitReached(Exception):
    pass


def _retry_after_seconds(error: openai.RateLimitError) -> float:
    header = error.response.headers.get("retry-after") if error.response else None
    if header:
        return float(header)
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(error))
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2))
    return 15.0


DEFAULT_MAX_WAIT_S = 300.0  # longer waits usually mean the daily token limit; overridable with --max-wait


def with_rate_limit_retry(fn, max_wait: float = DEFAULT_MAX_WAIT_S, max_attempts: int = 8):
    """Call fn(); on a rate-limit error wait as long as Groq asks, then try again.
    Waiting time is never included in measured latency because fn() re-measures on success."""
    for _ in range(max_attempts):
        try:
            return fn()
        except openai.RateLimitError as e:
            wait = _retry_after_seconds(e)
            if wait > max_wait:
                raise DailyLimitReached(f"Groq asks to wait {wait / 60:.0f} min (daily limit). Re-run later to resume.")
            print(f"    rate limited, waiting {wait:.0f}s")
            time.sleep(wait + 1)
    raise RuntimeError("Too many rate-limit retries")


def parse_judge_reply(text: str) -> tuple[bool | None, str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None, f"unparseable judge reply: {text[:100]}"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, f"invalid judge JSON: {match.group(0)[:100]}"
    return bool(data.get("supported")), str(data.get("explanation", ""))


def judge_citations(judge: GroqLLM, result, max_wait: float) -> tuple[bool | None, str]:
    cited = {s.id for s in result.sources}
    passages = "\n\n".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(result.hits, start=1) if i in cited)
    reply = with_rate_limit_retry(
        lambda: judge.complete(JUDGE_SYSTEM, JUDGE_PROMPT.format(passages=passages, answer=result.answer)),
        max_wait,
    )
    return parse_judge_reply(reply)


def evaluate_question(q: dict, pipeline: RAGPipeline, judge: GroqLLM, max_wait: float) -> dict:
    result = with_rate_limit_retry(lambda: pipeline.answer(q["question"]), max_wait)
    record = {
        "id": q["id"],
        "question": q["question"],
        "answerable": q["answerable"],
        "category": q["category"],
        "gold_urls": q["gold_urls"],
        "retrieved_urls": [h.chunk.url for h in result.hits],
        "top_score": result.top_score,
        "retrieval_ms": result.retrieval_ms,
        "generation_ms": result.generation_ms,
        "llm_status": result.status,
        "llm_reason": result.reason,
        "answer": result.answer,
        "cited_ids": [s.id for s in result.sources],
        "judge_supported": None,
        "judge_explanation": "",
    }
    if result.status == "answered":
        record["judge_supported"], record["judge_explanation"] = judge_citations(judge, result, max_wait)
    return record


def run(size: int, questions: list[dict], delay: float, max_wait: float) -> None:
    out_path = RESULTS / f"raw_chunk_{size}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.open()}
    todo = [q for q in questions if q["id"] not in done]
    print(f"\n== chunk_{size}: {len(done)} already done, {len(todo)} to go")

    # min_score=-1 disables the retrieval gate so the LLM sees every question;
    # report.py then simulates any threshold from the recorded top_score.
    pipeline = RAGPipeline(
        Retriever(settings.index_root / f"chunk_{size}"),
        GroqLLM(max_retries=0),
        min_score=-1.0,
    )
    judge = GroqLLM(model=settings.judge_model, max_retries=0)

    with out_path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(todo, start=1):
            record = evaluate_question(q, pipeline, judge, max_wait)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            verdict = {True: "supported", False: "UNSUPPORTED", None: "-"}[record["judge_supported"]]
            print(
                f"  [{i}/{len(todo)}] {q['id']} {record['llm_status']:<8} "
                f"score={record['top_score']:.2f} gen={record['generation_ms']:.0f}ms judge={verdict}"
            )
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[150, 400])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (for a quick try)")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds to pause between questions")
    parser.add_argument("--max-wait", type=float, default=DEFAULT_MAX_WAIT_S, help="longest rate-limit wait (s)")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.open()]
    if args.limit:
        questions = questions[: args.limit]
    RESULTS.mkdir(exist_ok=True)

    try:
        for size in args.sizes:
            run(size, questions, args.delay, args.max_wait)
    except DailyLimitReached as e:
        print(f"\nStopped: {e}")
        return
    print("\nDone. Build the report with: python -m eval.report")


if __name__ == "__main__":
    main()
