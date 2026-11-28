"""Split articles into overlapping, word-counted chunks.

Paragraphs are packed together until the chunk reaches `chunk_size` words, so chunks
usually end on a paragraph boundary. Each new chunk starts with the last `overlap`
words of the previous one, so a fact that spans a boundary is not lost.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    article_id: str
    title: str
    url: str
    text: str


def _split_long(paragraph: str, size: int) -> list[str]:
    words = paragraph.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    paragraphs: list[str] = []
    for p in text.split("\n\n"):
        p = p.strip()
        if not p:
            continue
        paragraphs.extend(_split_long(p, chunk_size) if len(p.split()) > chunk_size else [p])

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for p in paragraphs:
        n = len(p.split())
        if current and current_words + n > chunk_size:
            chunks.append("\n\n".join(current))
            tail = " ".join(chunks[-1].split()[-overlap:]) if overlap else ""
            current = [tail] if tail else []
            current_words = len(tail.split())
        current.append(p)
        current_words += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_article(article: dict, chunk_size: int, overlap: int) -> list[Chunk]:
    pieces = chunk_text(article["text"], chunk_size, overlap)
    return [
        Chunk(
            chunk_id=f"{article['id']}#{i}",
            article_id=article["id"],
            title=article["title"],
            url=article["url"],
            # Prefix the title so every chunk carries its topic, which helps retrieval.
            text=piece if i == 0 else f"{article['title']}\n\n{piece}",
        )
        for i, piece in enumerate(pieces)
    ]
