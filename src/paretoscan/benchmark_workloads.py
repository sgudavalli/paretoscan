"""Fixed prompts and row shapes for proxy-benchmark parquet evals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from paretoscan.eval_sampling import eval_row_ids
from paretoscan.experiment_runs import spec_from_parquet_path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_BENCHMARK = REPO_ROOT / "data" / "proxy_benchmark"

AMAZON_POLARITY_INSTRUCTIONS = "Is the customer review good or bad?"
AMAZON_POLARITY_CRITERIA = {"good": "Positive review", "bad": "Negative review"}

BANKING77_INSTRUCTIONS = "Which banking customer intent does this query express?"
JULIA_MAX_CRITERIA = 20


@dataclass(frozen=True, slots=True)
class BenchmarkWorkload:
    slug: str
    instructions: str
    criteria: dict[str, str]
    input_format: str
    class_names: tuple[str, ...]
    parquet_columns: tuple[str, ...]
    progress_noun: str = "rows"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def state_text(self, record: dict[str, Any]) -> str:
        if self.slug == "amazon_polarity":
            return f"{record['title']}\n{record['content']}"
        if self.slug == "banking77":
            return str(record["text"])
        raise ValueError(f"Unknown slug: {self.slug}")

    def label_id(self, record: dict[str, Any]) -> int:
        return int(record["label"])

    def name_for_label_id(self, label_id: int) -> str:
        return self.class_names[label_id]

    def label_id_for_prediction(self, prediction: str) -> int:
        key = prediction.strip()
        if key not in self.criteria:
            raise ValueError(f"Prediction {prediction!r} not in workload criteria.")
        return self.class_names.index(key)

    def strategy_supports(self, strategy_key: str) -> str | None:
        if self.num_classes <= JULIA_MAX_CRITERIA:
            return None
        if strategy_key in {"julia-1"}:
            return (
                f"{strategy_key} supports at most {JULIA_MAX_CRITERIA} choice labels; "
                f"{self.slug} has {self.num_classes}. Use a smaller-class dataset or "
                "skip this strategy for this workload."
            )
        return None


@lru_cache(maxsize=1)
def _banking77_class_names() -> tuple[str, ...]:
    labels_path = PROXY_BENCHMARK / "banking77" / "labels.json"
    if labels_path.is_file():
        names = json.loads(labels_path.read_text(encoding="utf-8"))
        return tuple(str(n) for n in names)
    from datasets import load_dataset

    feature = load_dataset("gtfintechlab/banking77", split="train").features["label"]
    return tuple(str(n) for n in feature.names)


def _banking77_criteria() -> dict[str, str]:
    return {name: name.replace("_", " ") for name in _banking77_class_names()}


def workload_for_slug(slug: str) -> BenchmarkWorkload:
    if slug == "amazon_polarity":
        return BenchmarkWorkload(
            slug=slug,
            instructions=AMAZON_POLARITY_INSTRUCTIONS,
            criteria=dict(AMAZON_POLARITY_CRITERIA),
            input_format="title + newline + review_body",
            class_names=("bad", "good"),
            parquet_columns=("label", "title", "content"),
            progress_noun="reviews",
        )
    if slug == "banking77":
        names = _banking77_class_names()
        return BenchmarkWorkload(
            slug=slug,
            instructions=BANKING77_INSTRUCTIONS,
            criteria=_banking77_criteria(),
            input_format="customer query text",
            class_names=names,
            parquet_columns=("label", "text"),
        )
    raise ValueError(f"No benchmark workload registered for slug {slug!r}")


def workload_for_parquet(parquet_path: Path) -> BenchmarkWorkload:
    slug = spec_from_parquet_path(parquet_path.resolve())
    return workload_for_slug(slug)


def parquet_row_count(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def fetch_parquet_rows(
    workload: BenchmarkWorkload, path: Path, row_ids: list[int]
) -> dict[int, dict[str, Any]]:
    need = set(row_ids)
    found: dict[int, dict[str, Any]] = {}
    offset = 0
    columns = list(workload.parquet_columns)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000, columns=columns):
        for index in range(batch.num_rows):
            row_id = offset + index
            if row_id in need:
                record = batch.slice(index, 1).to_pylist()[0]
                found[row_id] = record
        offset += batch.num_rows
        if len(found) == len(need):
            break
    missing = need - found.keys()
    if missing:
        raise RuntimeError(f"Missing row ids in parquet: {sorted(missing)[:5]}")
    return found


def selected_row_ids(*, row_count: int, sample_size: int, seed: int) -> list[int]:
    return eval_row_ids(row_count=row_count, sample_size=sample_size, seed=seed)


def classification_metrics(
    workload: BenchmarkWorkload,
    truth: list[int],
    predictions: list[int],
) -> dict[str, Any]:
    labels = list(range(workload.num_classes))
    target_names = list(workload.class_names)
    report = classification_report(
        truth,
        predictions,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(truth, predictions, labels=labels).tolist()
    return {
        "accuracy": accuracy_score(truth, predictions),
        "classification_report": report,
        "confusion_matrix": matrix,
        "confusion_matrix_order": target_names,
        "confusion_matrix_axes": "rows=actual, columns=predicted",
        "zero_division": 0,
    }


def iter_evaluation_rows(
    workload: BenchmarkWorkload,
    parquet_path: Path,
    selected: list[int],
) -> Any:
    rows = fetch_parquet_rows(workload, parquet_path, selected)
    for row_id in selected:
        record = rows[row_id]
        yield row_id, workload.label_id(record), workload.state_text(record)


def metrics_prompt_block(workload: BenchmarkWorkload) -> dict[str, Any]:
    block: dict[str, Any] = {
        "instructions": workload.instructions,
        "criteria": workload.criteria,
        "input": workload.input_format,
    }
    if workload.slug == "amazon_polarity":
        block["positive_class"] = "good (1)"
    else:
        block["task"] = f"{workload.num_classes}-way intent classification"
    return block
