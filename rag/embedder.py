"""Local text embeddings with fastembed (ONNX on CPU, no API key, no PyTorch)."""

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from rag.config import settings


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=settings.embed_model)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    # Unit-length vectors make inner product equal to cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.clip(norms, 1e-12, None)).astype("float32")


def embed_passages(texts: list[str]) -> np.ndarray:
    return _normalize(np.array(list(_model().passage_embed(texts, batch_size=64))))


def embed_query(text: str) -> np.ndarray:
    # query_embed adds the instruction prefix that bge models expect for search queries.
    return _normalize(np.array(list(_model().query_embed(text))))
