"""Per-row semantic classification via LM Studio OpenAI-compatible chat API."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any

from paretoscan.julia_filter import _criteria
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

DEFAULT_BASE = "http://127.0.0.1:1234/v1"
DEFAULT_MODEL = "qwen/qwen3-8b"
MODEL_ID = DEFAULT_MODEL
REVISION = "chat_zero_shot"
_LOCK = RLock()
_LABEL_RE = re.compile(r"\b(good|bad)\b", re.IGNORECASE)


@dataclass
class UsageTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    api_requests: int = 0
    last_model: str | None = None


_usage = UsageTotals()


def usage_totals() -> UsageTotals:
    return UsageTotals(
        input_tokens=_usage.input_tokens,
        output_tokens=_usage.output_tokens,
        api_requests=_usage.api_requests,
        last_model=_usage.last_model,
    )


def reset_usage() -> None:
    global _usage
    _usage = UsageTotals()


def _config() -> tuple[str, str, float, int, bool]:
    load_repo_dotenv()
    base = os.environ.get("LM_STUDIO_BASE_URL", DEFAULT_BASE).rstrip("/")
    model = os.environ.get("LM_STUDIO_MODEL", DEFAULT_MODEL)
    timeout = float(os.environ.get("LM_STUDIO_TIMEOUT_SEC", "300"))
    max_tokens = int(os.environ.get("LM_STUDIO_MAX_TOKENS", "8"))
    disable_thinking = os.environ.get("LM_STUDIO_DISABLE_THINKING", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    return base, model, timeout, max_tokens, disable_thinking


def _chat_request_body(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if disable_thinking:
        # Qwen3 in LM Studio: skip reasoning tokens (major speed win for classification).
        body["reasoning_effort"] = os.environ.get("LM_STUDIO_REASONING_EFFORT", "none")
    return body


def _post_chat(body: dict, *, timeout: float) -> dict:
    base, _, _, _, _ = _config()
    url = f"{base}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def server_healthy() -> bool:
    try:
        base, model, timeout, _, disable_thinking = _config()
        req = urllib.request.Request(f"{base.rstrip('/')}/models", method="GET")
        with urllib.request.urlopen(req, timeout=min(timeout, 10)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ids = [entry.get("id") for entry in payload.get("data") or [] if entry.get("id")]
        if model not in ids:
            return False
        probe = _post_chat(
            _chat_request_body(
                model=model,
                messages=[{"role": "user", "content": "Reply good or bad: nice product"}],
                max_tokens=8,
                disable_thinking=disable_thinking,
            ),
            timeout=timeout,
        )
        if probe.get("error"):
            return False
        message = (probe.get("choices") or [{}])[0].get("message") or {}
        _parse_label_from_message(message, {"good", "bad"})
        return True
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _parse_label_from_message(message: dict[str, Any], allowed: set[str]) -> str:
    parts = [message.get("content") or "", message.get("reasoning_content") or ""]
    for part in parts:
        if not part:
            continue
        text = part.strip().lower().strip(".!,;:")
        if text in allowed:
            return text
    combined = " ".join(p for p in parts if p)
    matches = list(_LABEL_RE.finditer(combined))
    if matches:
        label = matches[-1].group(1).lower()
        if label in allowed:
            return label
    raise ValueError(f"Model did not return good/bad in message: {message!r}")


def _build_messages(state: str, instructions: str, options: dict[str, str]) -> list[dict[str, str]]:
    criteria_lines = ", ".join(f"{k} ({v})" for k, v in options.items())
    system = (
        "You classify text for a database semantic filter. "
        "Respond with exactly one word, either good or bad, with no other text."
    )
    user = (
        f"{instructions.strip()}\n\n"
        f"Review:\n{state}\n\n"
        f"Allowed labels: {criteria_lines}\n"
        "Answer:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def sem_filter(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
) -> str | None:
    """One chat completion per row; NULL state skips the call."""
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = _criteria(criteria)
    allowed = set(options.keys())
    if allowed != {"bad", "good"}:
        raise ValueError("LM Studio benchmark expects criteria labels bad and good.")
    _, model, timeout, max_tokens, disable_thinking = _config()
    with _LOCK:
        payload = _post_chat(
            _chat_request_body(
                model=model,
                messages=_build_messages(state, instructions, options),
                max_tokens=max_tokens,
                disable_thinking=disable_thinking,
            ),
            timeout=timeout,
        )
        if payload.get("error"):
            err = payload["error"]
            raise RuntimeError(err.get("message") or str(err))
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        label = _parse_label_from_message(message, allowed)
        usage = payload.get("usage") or {}
        _usage.api_requests += 1
        _usage.input_tokens += int(usage.get("prompt_tokens") or 0)
        _usage.output_tokens += int(usage.get("completion_tokens") or 0)
        _usage.last_model = str(payload.get("model") or model)
        return label
