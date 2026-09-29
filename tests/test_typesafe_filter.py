"""TypeSafe sem_filter without live API calls."""

from unittest.mock import Mock

import pytest

from paretoscan import typesafe_filter


def test_null_state_skips_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    monkeypatch.setattr(typesafe_filter, "_client_model", lambda: (client, "jev-latest"))
    assert typesafe_filter.sem_filter(None, "Q?", {"good": "g", "bad": "b"}) is None
    client.system_one.assert_not_called()


def test_choice_result(monkeypatch: pytest.MonkeyPatch) -> None:
    choice = Mock()
    choice.choice = "good"
    response = Mock()
    response.choices = {"classification": choice}
    response.usage = Mock(input_tokens=10, output_tokens=2)
    response.model = "jev-1.13.0"
    client = Mock()
    client.system_one.return_value = response
    monkeypatch.setattr(typesafe_filter, "_client_model", lambda: (client, "jev-latest"))
    typesafe_filter.reset_usage()
    assert typesafe_filter.sem_filter("Nice product", "Good or bad?", CRITERIA) == "good"
    totals = typesafe_filter.usage_totals()
    assert totals.api_requests == 1
    assert totals.input_tokens == 10
    assert totals.output_tokens == 2
    assert totals.last_model == "jev-1.13.0"


CRITERIA = {"good": "Positive review", "bad": "Negative review"}
