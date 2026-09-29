"""Shared parquet eval loop for benchmark workloads."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from paretoscan.benchmark_workloads import (
    BenchmarkWorkload,
    classification_metrics,
    iter_evaluation_rows,
    metrics_prompt_block,
)


def run_labeled_eval_loop(
    *,
    workload: BenchmarkWorkload,
    parquet_path: Path,
    selected: list[int],
    predict: Callable[[str], str],
    output_dir: Path,
    save_predictions: bool,
    progress_every: int = 25,
) -> tuple[list[int], list[int], float]:
    truth: list[int] = []
    predictions: list[int] = []
    started = time.perf_counter()
    prediction_file = None if not save_predictions else (output_dir / "predictions.csv")
    csv_context = (
        open(prediction_file, "w", newline="") if prediction_file else nullcontext()
    )
    noun = workload.progress_noun
    with csv_context as file:
        writer = csv.writer(file) if file else None
        if writer:
            writer.writerow(
                [
                    "split",
                    "row_id",
                    "true_label",
                    "predicted_label",
                    "prediction",
                    "correct",
                    "seconds",
                ]
            )
        row_iter: Iterator[tuple[int, int, str]] = iter_evaluation_rows(
            workload, parquet_path, selected
        )
        for index, (row_id, label, state) in enumerate(row_iter, 1):
            row_started = time.perf_counter()
            prediction = predict(state)
            predicted_label = workload.label_id_for_prediction(prediction)
            truth.append(label)
            predictions.append(predicted_label)
            if writer:
                writer.writerow(
                    [
                        "test",
                        row_id,
                        label,
                        predicted_label,
                        prediction,
                        label == predicted_label,
                        time.perf_counter() - row_started,
                    ]
                )
                file.flush()
            if index % progress_every == 0 or index == len(selected):
                print(f"Evaluated {index}/{len(selected)} {noun}", flush=True)
    elapsed = time.perf_counter() - started
    return truth, predictions, elapsed


def base_metrics_payload(
    *,
    workload: BenchmarkWorkload,
    truth: list[int],
    predictions: list[int],
    elapsed: float,
    seed: int,
    metadata: Any,
    data_source: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    scored = classification_metrics(workload, truth, predictions)
    payload = {
        "dataset_metadata": metadata,
        "data_source": data_source,
        "split": "test",
        "sample_size": len(truth),
        "seed": seed,
        "sampling": "uniform without replacement; 0 samples means full split",
        **metrics_prompt_block(workload),
        **scored,
        "total_seconds_including_model_load": elapsed,
        f"{workload.progress_noun}_per_second_including_model_load": len(truth) / elapsed
        if elapsed
        else 0,
    }
    payload.update(extra)
    return payload
