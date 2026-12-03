"""Text embeddings. The model runs in-process (ONNX on CPU), so there is no embedding API to pay for."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import numpy as np

from app.config import get_settings


class Embedder(Protocol):
    dim: int

    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> list[np.ndarray]: ...


class FastEmbedder:
    """bge-small-en-v1.5 via fastembed: 384 dimensions, unit-normalised vectors."""

    def __init__(self, model_name: str, cache_dir: str, dim: int) -> None:
        from fastembed import TextEmbedding  # heavy import: only when the model is actually needed

        self.dim = dim
        self._model = TextEmbedding(model_name, cache_dir=cache_dir)

    def embed_query(self, text: str) -> np.ndarray:
        return next(iter(self._model.query_embed([text])))

    def embed_passages(self, texts: list[str]) -> list[np.ndarray]:
        return list(self._model.passage_embed(texts))


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    s = get_settings()
    return FastEmbedder(s.embedding_model, s.fastembed_cache, s.embedding_dim)
