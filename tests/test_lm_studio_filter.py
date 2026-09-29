"""LM Studio sem_filter without live server."""

from unittest.mock import patch

import pytest

from paretoscan import lm_studio_filter


def test_null_state() -> None:
    assert lm_studio_filter.sem_filter(None, "Q?", CRITERIA) is None


def test_parse_from_content(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "model": "qwen3-8b",
        "choices": [{"message": {"content": "good", "role": "assistant"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    monkeypatch.setattr(lm_studio_filter, "_post_chat", lambda *a, **k: payload)
    lm_studio_filter.reset_usage()
    assert lm_studio_filter.sem_filter("Nice", INSTRUCTIONS, CRITERIA) == "good"
    assert lm_studio_filter.usage_totals().api_requests == 1


def test_parse_from_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "model": "qwen/qwen3.8-27b",
        "choices": [
            {
                "message": {
                    "content": "",
                    "reasoning_content": "Positive review so answer bad or good -> good",
                }
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 20},
    }
    monkeypatch.setattr(lm_studio_filter, "_post_chat", lambda *a, **k: payload)
    assert lm_studio_filter.sem_filter("Great", INSTRUCTIONS, CRITERIA) == "good"


CRITERIA = {"good": "Positive review", "bad": "Negative review"}
INSTRUCTIONS = "Is the customer review good or bad?"
