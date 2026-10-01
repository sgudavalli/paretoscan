"""Proxy semantic filter: embedding model + trained logistic regression."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import joblib

from paretoscan.criteria import parse_criteria
from paretoscan.proxy_embeddings import DEFAULT_EMBED_MODEL, embed_texts

MODEL_ID = DEFAULT_EMBED_MODEL
REVISION = "logistic_regression"
_LOCK = RLock()
_model_dir_override: Path | None = None


def default_model_dir(
    embed_model: str | None = None,
    *,
    dataset_slug: str = "amazon_polarity",
) -> Path:
    slug = (embed_model or DEFAULT_EMBED_MODEL).replace("/", "__")
    return Path(__file__).resolve().parents[2] / "data" / "proxy_models" / dataset_slug / slug


def set_model_dir(path: Path | None) -> None:
    global _model_dir_override
    _model_dir_override = path
    _bundle.cache_clear()


def model_dir() -> Path:
    if _model_dir_override is not None:
        return _model_dir_override
    env_dir = os.environ.get("PROXY_LR_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return default_model_dir()


@lru_cache(maxsize=1)
def _bundle() -> tuple[Any, dict[str, Any]]:
    directory = model_dir()
    manifest_path = directory / "manifest.json"
    clf_path = directory / "classifier.joblib"
    if not manifest_path.is_file() or not clf_path.is_file():
        raise FileNotFoundError(
            f"Proxy classifier not found under {directory}. Train in paretoscan-train, then set "
            "PROXY_LR_MODEL_DIR or pass --model-dir to evaluate_proxy_lr.py:\n"
            "  cd ../paretoscan-train && uv run python scripts/train_proxy_lr.py --overwrite"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classifier = joblib.load(clf_path)
    return classifier, manifest


def manifest() -> dict[str, Any]:
    return dict(_bundle()[1])


def _class_names(meta: dict[str, Any]) -> tuple[str, ...]:
    names = meta.get("class_names")
    if names:
        return tuple(str(n) for n in names)
    return ("bad", "good")


def predict_labels(texts: list[str], *, batch_size: int = 64) -> list[str]:
    if not texts:
        return []
    with _LOCK:
        classifier, meta = _bundle()
        embed_model = meta.get("embed_model") or MODEL_ID
        vectors = embed_texts(embed_model, texts, batch_size=batch_size)
        preds = classifier.predict(vectors)
        names = _class_names(meta)
    return [names[int(p)] for p in preds]


def sem_filter(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
) -> str | None:
    """Classify with LR on embeddings; criteria must match the trained manifest."""
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = parse_criteria(criteria, max_labels=100)
    expected = set(_class_names(manifest()))
    if set(options.keys()) != expected:
        raise ValueError(
            f"Proxy LR expects criteria labels {sorted(expected)}; got {sorted(options.keys())}."
        )
    return predict_labels([state], batch_size=1)[0]
