"""Proxy LR sem_filter with mocked classifier (no sentence-transformers)."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from paretoscan import proxy_lr_filter


@pytest.fixture
def fake_bundle(tmp_path):
    directory = tmp_path / "proxy"
    directory.mkdir()
    clf = Mock()
    clf.predict.return_value = np.array([1])
    meta = {"embed_model": "test/embed", "class_names": ["bad", "good"]}
    with patch.object(proxy_lr_filter, "model_dir", return_value=directory):
        with patch.object(proxy_lr_filter, "_bundle", return_value=(clf, meta)):
            with patch(
                "paretoscan.proxy_lr_filter.embed_texts",
                return_value=np.zeros((1, 8), dtype=np.float32),
            ):
                yield clf


def test_null_state(fake_bundle: Mock) -> None:
    assert proxy_lr_filter.sem_filter(None, "Q?", CRITERIA) is None
    fake_bundle.predict.assert_not_called()


def test_predict_good(fake_bundle: Mock) -> None:
    assert proxy_lr_filter.sem_filter("Nice", INSTRUCTIONS, CRITERIA) == "good"
    fake_bundle.predict.assert_called_once()


CRITERIA = {"good": "Positive review", "bad": "Negative review"}
INSTRUCTIONS = "Is the customer review good or bad?"
