from rag.llm import FakeLLM
from rag.pipeline import NO_ANSWER, RAGPipeline, extract_citations, normalize_citations


def test_extract_citations_keeps_valid_unique_in_order():
    assert extract_citations("A [2]. B [1][2]. C [9].", num_passages=3) == [2, 1]
    assert extract_citations("no citations here", num_passages=3) == []


def test_normalize_citations_handles_other_styles():
    assert normalize_citations("Click Settings【2†L3-L4】.") == "Click Settings[2]."
    assert normalize_citations("Both apply [1, 3].") == "Both apply [1][3]."
    assert normalize_citations("Already fine [1].") == "Already fine [1]."


def test_gpt_oss_style_citations_are_accepted(relevant_retriever):
    llm = FakeLLM("Open Settings【1†L3-L4】. Enable 2FA【2†L5-L9】.")
    result = RAGPipeline(relevant_retriever, llm, min_score=0.6).answer("How do I enable 2FA?")
    assert result.status == "answered"
    assert result.answer == "Open Settings[1]. Enable 2FA[2]."


def test_answers_with_sources_when_evidence_is_good(relevant_retriever):
    llm = FakeLLM("Click New SSH key [1]. Then paste the key [2].")
    result = RAGPipeline(relevant_retriever, llm, min_score=0.6).answer("How do I add an SSH key?")

    assert result.status == "answered"
    assert [s.id for s in result.sources] == [1, 2]
    assert result.sources[0].url == "https://docs.github.com/en/a0"
    assert result.total_ms >= result.retrieval_ms


def test_declines_on_low_retrieval_score_without_calling_llm(irrelevant_retriever):
    llm = FakeLLM()
    result = RAGPipeline(irrelevant_retriever, llm, min_score=0.6).answer("Recipe for cake?")

    assert result.status == "declined"
    assert result.reason == "low_retrieval_score"
    assert llm.calls == 0  # no wasted API call
    assert result.sources == []


def test_declines_when_llm_says_not_enough_info(relevant_retriever):
    result = RAGPipeline(relevant_retriever, FakeLLM(NO_ANSWER), min_score=0.6).answer("Unrelated?")
    assert result.status == "declined"
    assert result.reason == "insufficient_evidence"


def test_declines_when_answer_has_no_valid_citations(relevant_retriever):
    result = RAGPipeline(relevant_retriever, FakeLLM("Just trust me, cite [7]."), min_score=0.6).answer("Q?")
    assert result.status == "declined"
    assert result.reason == "no_valid_citations"
