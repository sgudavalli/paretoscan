"""Check SQL integration and input handling without downloading a model."""

import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest

from paretoscan import julia_filter


def test_sql_filter_and_null(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Mock()
    engine.predict.return_value = {"answers": {"classification": {"choice": "good"}}}
    loader = Mock(return_value=engine)
    monkeypatch.setattr(julia_filter, "_engine", loader)
    with sqlite3.connect(":memory:") as connection:
        connection.create_function("sem_filter", 3, julia_filter.sem_filter)
        rows = connection.execute(
            """WITH reviews(review) AS (VALUES ('Lovely!'), (NULL))
            SELECT review FROM reviews
            WHERE sem_filter(review, 'Good or bad?', '["good", "bad"]') = 'good'
            """
        ).fetchall()
    assert rows == [("Lovely!",)]
    loader.assert_called_once()
    assert engine.predict.call_args.kwargs["questions"]["classification"]["criteria"] == {
        "good": "good",
        "bad": "bad",
    }


@pytest.mark.parametrize(
    "criteria",
    ["good or bad", '["good"]', ["good", "good"], {"good": "", "bad": "Negative"}, [1, 2], "null"],
)
def test_invalid_criteria_never_loads_model(
    monkeypatch: pytest.MonkeyPatch, criteria: object
) -> None:
    loader = Mock()
    monkeypatch.setattr(julia_filter, "_engine", loader)
    with pytest.raises(ValueError):
        julia_filter.sem_filter("Review", "Classify", criteria)
    loader.assert_not_called()


def test_engine_is_loaded_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import julia

    weights = tmp_path / "Julia-1"
    weights.mkdir()
    (weights / "config.json").write_text("{}", encoding="utf-8")
    load = Mock()
    monkeypatch.setattr(julia, "load_model", load)
    monkeypatch.setattr(julia_filter, "model_dir", lambda: weights)
    julia_filter._engine.cache_clear()
    try:
        assert julia_filter._engine() is julia_filter._engine()
        load.assert_called_once_with(str(weights), device="cpu", strict_encoding=True)
    finally:
        julia_filter._engine.cache_clear()


def test_engine_requires_local_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "Julia-1"
    monkeypatch.setattr(julia_filter, "model_dir", lambda: missing)
    julia_filter._engine.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="Julia-1 weights not found"):
            julia_filter._engine()
    finally:
        julia_filter._engine.cache_clear()
