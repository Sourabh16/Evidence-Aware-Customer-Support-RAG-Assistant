"""Turn raw eval results into a comparison report (no API calls).

    python -m eval.report                    # uses the threshold from settings (MIN_SCORE)
    python -m eval.report --threshold 0.65

Writes eval/results/compare.md and eval/results/metrics.json.
"""

import argparse
import json
from pathlib import Path

from eval.metrics import final_outcome, summarize
from rag.config import settings

RESULTS = Path(__file__).resolve().parent / "results"
SWEEP = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

ROWS = [
    ("Top-5 retrieval hit rate", "hit_at_5", "pct"),
    ("Top-1 retrieval hit rate", "hit_at_1", "pct"),
    ("MRR", "mrr", "num"),
    ("Citation support rate (answered)", "citation_support_rate", "pct"),
    ("Answer rate on answerable Qs", "answer_rate_answerable", "pct"),
    ("Decline rate on unanswerable Qs", "decline_rate_unanswerable", "pct"),
    ("LLM calls saved by retrieval gate", "llm_calls_saved_rate", "pct"),
    ("Latency p50 (ms)", "latency_p50_ms", "ms"),
    ("Latency p95 (ms)", "latency_p95_ms", "ms"),
    ("Mean retrieval time (ms)", "retrieval_mean_ms", "ms"),
    ("Mean generation time (ms)", "generation_mean_ms", "ms"),
]


def fmt(value: float, kind: str) -> str:
    return {"pct": f"{value * 100:.1f}%", "num": f"{value:.3f}", "ms": f"{value:,.0f}"}[kind]


def load(size: int) -> list[dict]:
    path = RESULTS / f"raw_chunk_{size}.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[150, 400])
    parser.add_argument("--threshold", type=float, default=settings.min_score)
    args = parser.parse_args()

    data = {size: load(size) for size in args.sizes}
    data = {s: recs for s, recs in data.items() if recs}
    if not data:
        raise SystemExit("No results found. Run: python -m eval.run_eval")

    metrics = {s: summarize(recs, args.threshold) for s, recs in data.items()}
    sizes = list(data)
    n = next(iter(metrics.values()))

    lines = [
        "# Evaluation: chunk size comparison",
        "",
        f"- Questions: **{n['n_answerable']} answerable + {n['n_unanswerable']} unanswerable**",
        f"- Generator: `{settings.llm_model}` · Judge: `{settings.judge_model}` · Embeddings: `{settings.embed_model}`",
        f"- Retrieval threshold (MIN_SCORE): **{args.threshold:.2f}** · top-k: {settings.top_k}",
        "",
    ]
    counts = {s: len(recs) for s, recs in data.items()}
    if len(set(counts.values())) > 1:
        lines += [f"> ⚠️ Incomplete run — results per chunk size: {counts}. Re-run `python -m eval.run_eval`.", ""]
    lines += [
        "| Metric | " + " | ".join(f"{s} words" for s in sizes) + " |",
        "|---|" + "---|" * len(sizes),
    ]
    for label, key, kind in ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt(metrics[s][key], kind) for s in sizes) + " |")

    lines += [
        "",
        "## Threshold sweep",
        "Answer rate on answerable Qs / decline rate on unanswerable Qs / share of all Qs "
        "stopped before the LLM call, for different MIN_SCORE values (simulated from the same run).",
        "",
        "| MIN_SCORE | " + " | ".join(f"{s}w answer / decline / LLM saved" for s in sizes) + " |",
        "|---|" + "---|" * len(sizes),
    ]
    for t in SWEEP:
        cells = []
        for s in sizes:
            m = summarize(data[s], t)
            cells.append(
                f"{m['answer_rate_answerable'] * 100:.0f}% / {m['decline_rate_unanswerable'] * 100:.0f}%"
                f" / {m['llm_calls_saved_rate'] * 100:.0f}%"
            )
        lines.append(f"| {t:.2f} | " + " | ".join(cells) + " |")

    for s in sizes:
        lines += ["", f"## Failures — chunk {s} words", ""]
        for r in data[s]:
            status, reason, _ = final_outcome(r, args.threshold)
            problem = None
            if r["answerable"] and status == "declined":
                problem = f"wrongly declined ({reason})"
            elif not r["answerable"] and status == "answered":
                problem = "answered an unanswerable question"
            elif status == "answered" and r["judge_supported"] is False:
                problem = f"unsupported citation: {r['judge_explanation']}"
            if problem:
                lines.append(f"- `{r['id']}` {r['question']} — {problem}")

    (RESULTS / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines[:8 + len(ROWS)]))
    print(f"\nFull report: {RESULTS / 'compare.md'}")


if __name__ == "__main__":
    main()
