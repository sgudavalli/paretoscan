"""Proxy semantic filter: embedding model + trained logistic regression."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import joblib

from paretoscan.julia_filter import _criteria
from paretoscan.proxy_embeddings import DEFAULT_EMBED_MODEL, embed_texts

MODEL_ID = DEFAULT_EMBED_MODEL
REVISION = "logistic_regression"
_LABELS = ("bad", "good")
_LOCK = RLock()
_model_dir_override: Path | None = None


def default_model_dir(embed_model: str | None = None) -> Path:
    slug = (embed_model or DEFAULT_EMBED_MODEL).replace("/", "__")
    return Path(__file__).resolve().parents[2] / "data" / "proxy_models" / "amazon_polarity" / slug


def set_model_dir(path: Path | None) -> None:
    global _model_dir_override
    _model_dir_override = path
    _bundle.cache_clear()


def model_dir() -> Path:
    if _model_dir_override is not None:
        return _model_dir_override
    return default_model_dir()


@lru_cache(maxsize=1)
def _bundle() -> tuple[Any, dict[str, Any]]:
    directory = model_dir()
    manifest_path = directory / "manifest.json"
    clf_path = directory / "classifier.joblib"
    if not manifest_path.is_file() or not clf_path.is_file():
        raise FileNotFoundError(
            f"Proxy classifier not found under {directory}. Train first:\n"
            "  uv run python scripts/train_proxy_lr.py --embed-model "
            f"{DEFAULT_EMBED_MODEL}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classifier = joblib.load(clf_path)
    return classifier, manifest


def manifest() -> dict[str, Any]:
    return dict(_bundle()[1])


def predict_labels(texts: list[str], *, batch_size: int = 64) -> list[str]:
    if not texts:
        return []
    with _LOCK:
        classifier, meta = _bundle()
        embed_model = meta.get("embed_model") or MODEL_ID
        vectors = embed_texts(embed_model, texts, batch_size=batch_size)
        preds = classifier.predict(vectors)
    return [_LABELS[int(p)] for p in preds]


def sem_filter(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
) -> str | None:
    """Classify with LR on embeddings; criteria must be benchmark good/bad labels."""
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = _criteria(criteria)
    if set(options.keys()) != {"bad", "good"}:
        raise ValueError("Proxy LR benchmark expects criteria labels bad and good.")
    return predict_labels([state], batch_size=1)[0]
