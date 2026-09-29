"""Sentence-transformer embeddings for proxy approximators."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def load_embedder(model_id: str) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


def embed_texts(model_id: str, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
    """Return float32 matrix (n, dim)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = load_embedder(model_id)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 256,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)
