"""Pure metric functions. They work on the raw records written by run_eval.py, so the
report can be recomputed (e.g. for a different threshold) without calling any API."""

import math


def first_gold_rank(retrieved_urls: list[str], gold_urls: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk from a gold article, or None if absent."""
    for rank, url in enumerate(retrieved_urls, start=1):
        if url in gold_urls:
            return rank
    return None


def final_outcome(record: dict, threshold: float) -> tuple[str, str | None, float]:
    """What the deployed pipeline would return at this similarity threshold.

    The eval calls the LLM for every question, so any threshold can be simulated:
    below it the question is declined right after retrieval (and the LLM time is not spent).
    Returns (status, reason, total_latency_ms).
    """
    if record["top_score"] < threshold:
        return "declined", "low_retrieval_score", record["retrieval_ms"]
    return record["llm_status"], record["llm_reason"], record["retrieval_ms"] + record["generation_ms"]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[k]


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def summarize(records: list[dict], threshold: float) -> dict:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    # Retrieval quality (answerable questions only)
    ranks = [first_gold_rank(r["retrieved_urls"], r["gold_urls"]) for r in answerable]
    hit_at_5 = sum(1 for rank in ranks if rank is not None and rank <= 5)
    hit_at_1 = sum(1 for rank in ranks if rank == 1)
    mrr = sum(1 / rank for rank in ranks if rank) / len(answerable) if answerable else 0.0

    outcomes = {r["id"]: final_outcome(r, threshold) for r in records}
    answered = [r for r in records if outcomes[r["id"]][0] == "answered"]

    # Citation support: of the answers we actually return, how many are backed by their citations?
    judged = [r for r in answered if r.get("judge_supported") is not None]
    supported = sum(1 for r in judged if r["judge_supported"])

    # Abstention behaviour
    answered_ok = sum(1 for r in answerable if outcomes[r["id"]][0] == "answered")
    declined_unans = sum(1 for r in unanswerable if outcomes[r["id"]][0] == "declined")

    # Questions stopped by the retrieval gate never reach the LLM: saved cost and latency.
    gated = sum(1 for r in records if outcomes[r["id"]][1] == "low_retrieval_score")

    latencies = [outcomes[r["id"]][2] for r in records]
    gen_latencies = [r["generation_ms"] for r in records if outcomes[r["id"]][2] > r["retrieval_ms"]]

    return {
        "threshold": threshold,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_at_5": _rate(hit_at_5, len(answerable)),
        "hit_at_1": _rate(hit_at_1, len(answerable)),
        "mrr": round(mrr, 4),
        "answer_rate_answerable": _rate(answered_ok, len(answerable)),
        "false_decline_rate": _rate(len(answerable) - answered_ok, len(answerable)),
        "decline_rate_unanswerable": _rate(declined_unans, len(unanswerable)),
        "llm_calls_saved_rate": _rate(gated, len(records)),
        "citation_support_rate": _rate(supported, len(judged)),
        "n_judged": len(judged),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "retrieval_mean_ms": round(sum(r["retrieval_ms"] for r in records) / len(records), 1) if records else 0.0,
        "generation_mean_ms": round(sum(gen_latencies) / len(gen_latencies), 1) if gen_latencies else 0.0,
    }
