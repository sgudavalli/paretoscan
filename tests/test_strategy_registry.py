import pytest

from paretoscan.strategy_registry import get_strategy


def test_julia_is_decision_model() -> None:
    defn = get_strategy("julia-1")
    assert defn.model_family == "decision_model"
    assert defn.product == "Julia-1"


def test_typesafe_is_system_one() -> None:
    defn = get_strategy("typesafe-ai")
    assert defn.model_family == "system_one"
    assert defn.product == "Jev"


def test_contrastive_lm_is_system_one() -> None:
    defn = get_strategy("contrastive-lm")
    assert defn.model_family == "system_one"
    assert defn.product == "CLM-v0.1-8B"


def test_proxy_lr_is_decision_model() -> None:
    defn = get_strategy("proxy-lr")
    assert defn.model_family == "decision_model"
    assert "MiniLM" in defn.default_model_id


def test_taxonomy_payload() -> None:
    block = get_strategy("typesafe-ai").taxonomy_payload(resolved_model="jev-1.13.0")
    assert block["family"] == "system_one"
    assert block["resolved_model"] == "jev-1.13.0"


def test_unknown_strategy() -> None:
    with pytest.raises(KeyError, match="Unknown strategy"):
        get_strategy("not-registered")
