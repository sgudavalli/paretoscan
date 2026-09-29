"""Contrastive-LM (local clm-serve) System One classification via ``clm`` client."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock
from typing import Any

from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

DEFAULT_MODEL = "clm-latest"
MODEL_ID = "CLM_v0.1-8B"
REVISION = "v0.1"
_QUESTION_KEY = "classification"
_LOCK = RLock()


@dataclass
class UsageTotals:
    billing_units: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    api_requests: int = 0
    last_model: str | None = None


_usage = UsageTotals()


def usage_totals() -> UsageTotals:
    return UsageTotals(
        billing_units=_usage.billing_units,
        input_tokens=_usage.input_tokens,
        output_tokens=_usage.output_tokens,
        api_requests=_usage.api_requests,
        last_model=_usage.last_model,
    )


def reset_usage() -> None:
    global _usage
    _usage = UsageTotals()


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
    if not 2 <= len(options) <= 100:
        raise ValueError("Choice requires 2 to 100 criteria.")
    if not all(
        isinstance(label, str)
        and label.strip()
        and isinstance(description, str)
        and description.strip()
        for label, description in options.items()
    ):
        raise ValueError("Criteria labels and descriptions must be nonempty strings.")
    return options


@lru_cache(maxsize=1)
def _client_model() -> tuple[Any, str]:
    load_repo_dotenv()
    from clm import CLMClient

    model = os.environ.get("CLM_DEFAULT_MODEL", DEFAULT_MODEL)
    base_url = os.environ.get("CLM_BASE_URL")
    return CLMClient(base_url=base_url, model=model), model


def server_healthy() -> bool:
    """Return True when ``CLM_BASE_URL`` (default :8700) responds to ``/health``."""
    try:
        client, _ = _client_model()
        return client.health()
    except Exception:  # noqa: BLE001
        return False


def sem_filter(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
) -> str | None:
    """Return the chosen label; NULL input returns NULL without a CLM call."""
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = _criteria(criteria)
    with _LOCK:
        client, _ = _client_model()
        response = client.system_one(
            state=state,
            questions={
                _QUESTION_KEY: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": options,
                },
            },
        )
        _usage.api_requests += 1
        _usage.billing_units += int(response.usage.billing_units or 0)
        if response.usage.input_tokens is not None:
            _usage.input_tokens += int(response.usage.input_tokens)
        if response.usage.output_tokens is not None:
            _usage.output_tokens += int(response.usage.output_tokens)
        if response.model:
            _usage.last_model = str(response.model)
        answer = response.answers[_QUESTION_KEY]
        return answer.choice
