"""Reusable Julia-1 classification for Python and SQL user-defined functions."""

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

MODEL_ID = "SupersonicLabs/Julia-1"
REVISION = "a85b127321d580d65176c89ced8273f305745d85"
_LOCK = RLock()


def model_dir() -> Path:
    """Git-ignored checkpoint directory (populate via Hugging Face CLI, not at inference time)."""
    return Path(__file__).resolve().parents[2] / "data" / "Julia-1"


def _require_model_dir() -> Path:
    directory = model_dir()
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(
            f"Julia-1 weights not found under {directory}. Download once, then re-run:\n"
            f"  uv run huggingface-cli download {MODEL_ID} "
            f"--revision {REVISION} --local-dir {directory}"
        )
    return directory


@lru_cache(maxsize=1)
def _engine() -> Any:
    from julia import load_model

    return load_model(str(_require_model_dir()), device="cpu", strict_encoding=True)


def _criteria(value: Mapping[str, str] | Sequence[str] | str) -> dict[str, str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError('SQL criteria must be JSON, e.g. ["good", "bad"].') from exc
    if isinstance(value, Mapping):
        options = dict(value)
    elif isinstance(value, (list, tuple)):
        if not all(isinstance(label, str) and label.strip() for label in value):
            raise ValueError("Criteria labels must be nonempty strings.")
        options = {label: label for label in value}
        if len(options) != len(value):
            raise ValueError("Criteria labels must be unique.")
    else:
        raise ValueError("Criteria must be a mapping, a list of labels, or their JSON encoding.")
    if not 2 <= len(options) <= 20:
        raise ValueError("Julia requires 2 to 20 criteria.")
    if not all(
        isinstance(label, str)
        and label.strip()
        and isinstance(description, str)
        and description.strip()
        for label, description in options.items()
    ):
        raise ValueError("Criteria labels and descriptions must be nonempty strings.")
    return options


def sem_filter(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
) -> str | None:
    """Return the chosen label; SQL NULL input returns NULL without inference.

    Python criteria may be a label list or a label-to-description mapping.
    SQL callers pass the same structure as JSON text. The CPU model loads
    lazily once per process; calls are serialized to share that model safely.
    Inference errors propagate rather than silently dropping database rows.
    """
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = _criteria(criteria)
    with _LOCK:
        result = _engine().predict(
            state=state,
            questions={
                "classification": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": options,
                }
            },
        )
    return result["answers"]["classification"]["choice"]
