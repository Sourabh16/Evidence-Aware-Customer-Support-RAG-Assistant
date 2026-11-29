from eval.metrics import final_outcome, first_gold_rank, percentile, summarize
from eval.run_eval import parse_judge_reply


def record(id, answerable, top_score, llm_status="answered", judge=True, rank_gold=1):
    urls = [f"u{i}" for i in range(1, 6)]
    return {
        "id": id,
        "answerable": answerable,
        "gold_urls": [f"u{rank_gold}"] if answerable and rank_gold else [],
        "retrieved_urls": urls,
        "top_score": top_score,
        "retrieval_ms": 10.0,
        "generation_ms": 1000.0,
        "llm_status": llm_status,
        "llm_reason": None if llm_status == "answered" else "insufficient_evidence",
        "judge_supported": judge if llm_status == "answered" else None,
    }


def test_first_gold_rank():
    assert first_gold_rank(["a", "b", "c"], ["c"]) == 3
    assert first_gold_rank(["a", "b"], ["z"]) is None


def test_final_outcome_applies_threshold():
    r = record("q", True, top_score=0.55)
    assert final_outcome(r, 0.60) == ("declined", "low_retrieval_score", 10.0)
    assert final_outcome(r, 0.50) == ("answered", None, 1010.0)


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == 5
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10
    assert percentile([], 50) == 0.0


def test_summarize_counts():
    records = [
        record("a1", True, 0.9, judge=True, rank_gold=1),
        record("a2", True, 0.8, judge=False, rank_gold=3),
        record("a3", True, 0.7, rank_gold=None),  # gold not retrieved
        record("u1", False, 0.4, llm_status="answered"),  # caught by threshold
        record("u2", False, 0.7, llm_status="declined"),  # caught by LLM
    ]
    m = summarize(records, threshold=0.6)
    assert m["hit_at_5"] == round(2 / 3, 4)
    assert m["hit_at_1"] == round(1 / 3, 4)
    assert m["answer_rate_answerable"] == 1.0
    assert m["decline_rate_unanswerable"] == 1.0
    assert m["llm_calls_saved_rate"] == round(1 / 5, 4)  # u1 stopped by the threshold
    assert m["n_judged"] == 3 and m["citation_support_rate"] == round(2 / 3, 4)


def test_parse_judge_reply():
    assert parse_judge_reply('{"supported": true, "explanation": "ok"}') == (True, "ok")
    assert parse_judge_reply('<think>hmm</think>\n{"supported": false, "explanation": "no"}') == (False, "no")
    assert parse_judge_reply("no json")[0] is None
