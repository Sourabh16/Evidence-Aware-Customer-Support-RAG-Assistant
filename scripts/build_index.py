"""Chunk the cleaned articles and build a FAISS index for one chunk size.

Usage:
    python -m scripts.build_index --size 150 --overlap 25
    python -m scripts.build_index --size 400 --overlap 50
"""

import argparse
import json
import time

from rag.chunker import chunk_article
from rag.config import settings
from rag.retriever import build_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=settings.chunk_size, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    args = parser.parse_args()

    with settings.articles_path.open(encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]

    chunks = [c for a in articles for c in chunk_article(a, args.size, args.overlap)]
    out_dir = settings.index_root / f"chunk_{args.size}"

    start = time.perf_counter()
    build_index(chunks, out_dir)
    print(
        f"Indexed {len(chunks)} chunks from {len(articles)} articles "
        f"(size={args.size}, overlap={args.overlap}) in {time.perf_counter() - start:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
