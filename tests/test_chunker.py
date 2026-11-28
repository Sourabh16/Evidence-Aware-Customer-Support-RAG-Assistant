import pytest

from rag.chunker import chunk_article, chunk_text


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", chunk_size=50, overlap=5) == ["hello world"]


def test_chunks_respect_size_limit():
    text = "\n\n".join(words(30, prefix=f"p{j}_") for j in range(10))  # 10 paragraphs x 30 words
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 100 + 10 for c in chunks)  # size + carried-over overlap


def test_overlap_is_carried_into_next_chunk():
    text = "\n\n".join(words(30, prefix=f"p{j}_") for j in range(6))
    chunks = chunk_text(text, chunk_size=60, overlap=5)
    tail_of_first = chunks[0].split()[-5:]
    assert chunks[1].split()[:5] == tail_of_first


def test_very_long_paragraph_is_split():
    chunks = chunk_text(words(250), chunk_size=100, overlap=0)
    assert len(chunks) == 3


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("x", chunk_size=10, overlap=10)


def test_chunk_article_keeps_metadata_and_title():
    article = {"id": "a1", "title": "My Title", "url": "https://x", "text": "\n\n".join([words(80)] * 3)}
    chunks = chunk_article(article, chunk_size=100, overlap=10)
    assert all(c.url == "https://x" and c.article_id == "a1" for c in chunks)
    assert chunks[1].text.startswith("My Title")
    assert chunks[0].chunk_id == "a1#0"
