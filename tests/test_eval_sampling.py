import pytest

from paretoscan.eval_sampling import eval_row_ids, train_row_ids_excluding_eval


def test_eval_row_ids_sample() -> None:
    ids = eval_row_ids(row_count=100, sample_size=10, seed=42)
    assert len(ids) == 10
    assert ids == sorted(ids)
    assert len(set(ids)) == 10


def test_train_excludes_eval() -> None:
    train_ids, eval_ids = train_row_ids_excluding_eval(
        row_count=100,
        train_samples=20,
        train_seed=1,
        eval_sample_size=15,
        eval_seed=42,
    )
    assert len(train_ids) == 20
    assert len(eval_ids) == 15
    assert set(train_ids).isdisjoint(eval_ids)
