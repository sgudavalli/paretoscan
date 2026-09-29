"""Test invalid LM replies and fallback."""

from unittest.mock import Mock

import pytest

from paretoscan import lm_studio_filter


def test_null_state() -> None:
    assert lm_studio_filter.sem_filter(None, "Q?", CRITERIA) is None


def test_mixed_then_good_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    mixed = {"role": "assistant", "content": "Mixed", "reasoning_content": ""}
    good = {"role": "assistant", "content": "good", "reasoning_content": ""}
    payloads = [
        {"model": "qwen/qwen3-8b", "choices": [{"message": mixed}], "usage": {}},
        {"model": "qwen/qwen3-8b", "choices": [{"message": good}], "usage": {}},
    ]

    def fake_post(body, *, timeout):
        return payloads.pop(0)

    monkeypatch.setattr(lm_studio_filter, "_post_chat", fake_post)
    lm_studio_filter.reset_usage()
    assert lm_studio_filter.sem_filter("Ambiguous review", INSTRUCTIONS, CRITERIA) == "good"
    assert lm_studio_filter.invalid_label_fallbacks() == 0


def test_all_invalid_falls_back_to_bad(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_msg = {"role": "assistant", "content": "Mixed", "reasoning_content": ""}
    payload = {
        "model": "qwen/qwen3-8b",
        "choices": [{"message": bad_msg}],
        "usage": {},
    }
    monkeypatch.setattr(lm_studio_filter, "_post_chat", lambda *a, **k: payload)
    lm_studio_filter.reset_usage()
    assert lm_studio_filter.sem_filter("Review", INSTRUCTIONS, CRITERIA) == "bad"
    assert lm_studio_filter.invalid_label_fallbacks() == 1


CRITERIA = {"good": "Positive review", "bad": "Negative review"}
INSTRUCTIONS = "Is the customer review good or bad?"
