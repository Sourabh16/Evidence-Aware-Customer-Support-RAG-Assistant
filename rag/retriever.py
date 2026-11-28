"""Build, save, load and search the FAISS vector index."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from rag.chunker import Chunk
from rag.embedder import embed_passages, embed_query

INDEX_FILE = "faiss.index"
CHUNKS_FILE = "chunks.jsonl"


@dataclass
class Hit:
    score: float
    chunk: Chunk


def build_index(chunks: list[Chunk], out_dir: Path) -> None:
    vectors = embed_passages([c.text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search, inner product = cosine
    index.add(vectors)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / INDEX_FILE))
    with (out_dir / CHUNKS_FILE).open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


class Retriever:
    def __init__(self, index_dir: Path):
        if not (index_dir / INDEX_FILE).exists():
            raise FileNotFoundError(
                f"No index in {index_dir}. Build it with: python -m scripts.build_index"
            )
        self.index = faiss.read_index(str(index_dir / INDEX_FILE))
        with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as f:
            self.chunks = [Chunk(**json.loads(line)) for line in f]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores, ids = self.index.search(embed_query(query), k)
        return [
            Hit(score=float(s), chunk=self.chunks[i])
            for s, i in zip(scores[0], ids[0], strict=True)
            if i != -1
        ]

    @staticmethod
    def best_score(hits: list[Hit]) -> float:
        return max((h.score for h in hits), default=float(np.float32(0)))
