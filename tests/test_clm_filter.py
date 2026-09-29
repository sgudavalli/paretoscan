"""CLM sem_filter without live clm-serve."""

from unittest.mock import Mock

import pytest

from paretoscan import clm_filter


def test_null_state_skips_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    client.health.return_value = True
    monkeypatch.setattr(clm_filter, "_client_model", lambda: (client, "clm-latest"))
    assert clm_filter.sem_filter(None, "Q?", {"good": "g", "bad": "b"}) is None
    client.system_one.assert_not_called()


def test_choice_result(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = Mock()
    answer.choice = "good"
    response = Mock()
    response.answers = {"classification": answer}
    response.usage = Mock(billing_units=1, input_tokens=0, output_tokens=0)
    response.model = "CLM_v0.1-8B"
    client = Mock()
    client.system_one.return_value = response
    monkeypatch.setattr(clm_filter, "_client_model", lambda: (client, "clm-latest"))
    clm_filter.reset_usage()
    assert clm_filter.sem_filter("Nice product", "Good or bad?", CRITERIA) == "good"
    totals = clm_filter.usage_totals()
    assert totals.api_requests == 1
    assert totals.billing_units == 1
    assert totals.last_model == "CLM_v0.1-8B"


CRITERIA = {"good": "Positive review", "bad": "Negative review"}
