"""Disjoint train/test row sampling for proxy-benchmark parquet evals."""

from __future__ import annotations

import random


def eval_row_ids(*, row_count: int, sample_size: int, seed: int) -> list[int]:
    """Same rule as evaluate_julia: 0 means full split."""
    ids = list(range(row_count))
    if sample_size == 0:
        return ids
    return sorted(random.Random(seed).sample(ids, sample_size))


def train_row_ids_excluding_eval(
    *,
    row_count: int,
    train_samples: int,
    train_seed: int,
    eval_sample_size: int,
    eval_seed: int,
) -> tuple[list[int], list[int]]:
    """Return (train_ids, eval_ids) with no overlap when train_samples > 0."""
    eval_ids = eval_row_ids(row_count=row_count, sample_size=eval_sample_size, seed=eval_seed)
    eval_set = set(eval_ids)
    pool = [i for i in range(row_count) if i not in eval_set]
    if train_samples <= 0 or train_samples > len(pool):
        raise ValueError(
            f"train_samples must be in 1..{len(pool)} (excluding eval holdout), got {train_samples}"
        )
    train_ids = sorted(random.Random(train_seed).sample(pool, train_samples))
    return train_ids, eval_ids
