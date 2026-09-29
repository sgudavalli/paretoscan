"""Compare zero-shot and few-shot Julia; standalone request, no Kanban task.

Run: uv run python scripts/compare_julia.py --samples 200 --seed 42
Uses proxy-benchmark test parquet and Hugging Face train split for few-shot examples.
Results under data/benchmark_runs/julia-1/runs/<run_id>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from paretoscan.experiment_runs import (
    JuliaCompareRunSpec,
    finalize_run,
    prepare_run_directory,
    refresh_strategy_index,
    spec_from_parquet_path,
    write_compare_run_manifest,
)
from paretoscan.julia_few_shot import sem_filter_few_shot
from paretoscan.julia_filter import MODEL_ID, REVISION, sem_filter

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_PROXY_PARQUET = DATA_DIR / "proxy_benchmark/amazon_polarity/data.parquet"
STRATEGY = "julia-1"
INSTRUCTIONS = "Is the customer review good or bad?"
CRITERIA = {"good": "Positive review", "bad": "Negative review"}
FEW_SHOT_SUFFIX = (
    "Use the labeled examples as guidance. Classify only the review under "
    "'Review to classify', not the examples."
)
AMAZON_POLARITY_ID = "fancyzhx/amazon_polarity"


def _parquet_row_count(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def _fetch_parquet_rows(path: Path, row_ids: list[int]) -> dict[int, dict[str, Any]]:
    need = set(row_ids)
    found: dict[int, dict[str, Any]] = {}
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=10_000,
        columns=["label", "title", "content"],
    ):
        for index in range(batch.num_rows):
            row_id = offset + index
            if row_id in need:
                found[row_id] = batch.slice(index, 1).to_pylist()[0]
        offset += batch.num_rows
        if len(found) == len(need):
            break
    missing = need - found.keys()
    if missing:
        raise RuntimeError(f"Missing row ids in parquet: {sorted(missing)[:5]}")
    return found


def select_examples_hf(seed: int) -> list[dict]:
    """Pick two short training reviews per class from the HF train split."""
    train = load_dataset(AMAZON_POLARITY_ID, split="train")
    rng = random.Random(seed)
    examples: list[dict] = []
    for label in (0, 1):
        candidates = [
            index
            for index in range(len(train))
            if train[index]["label"] == label
            and len(f"{train[index]['title']}\n{train[index]['content']}") <= 600
        ]
        if len(candidates) < 2:
            raise ValueError("Need at least two short training reviews per class in HF train.")
        for index in rng.sample(candidates, 2):
            row = train[index]
            examples.append(
                {
                    "split": "train",
                    "row_id": index,
                    "text": f"{row['title']}\n{row['content']}",
                    "label": "good" if label else "bad",
                }
            )
    rng.shuffle(examples)
    return examples


def main() -> None:
    """Run both approaches and report comparable macro F1 scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PROXY_PARQUET,
        help=f"Test parquet (default: {DEFAULT_PROXY_PARQUET})",
    )
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--example-seed", type=int, default=123)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")

    parquet_path = args.parquet.resolve()
    if not parquet_path.is_file():
        parser.error(f"Parquet not found: {parquet_path}")

    row_count = _parquet_row_count(parquet_path)
    if row_count == 0 or (args.samples and args.samples > row_count):
        parser.error(f"Requested {args.samples} rows; parquet has {row_count} test rows")

    selected = (
        sorted(random.Random(args.seed).sample(list(range(row_count)), args.samples))
        if args.samples
        else list(range(row_count))
    )
    spec = JuliaCompareRunSpec(
        dataset_slug=spec_from_parquet_path(parquet_path),
        sample_size=len(selected),
        seed=args.seed,
        example_seed=args.example_seed,
        tag=args.tag,
    )
    run_id = spec.run_id()
    try:
        output = prepare_run_directory(STRATEGY, run_id, overwrite=args.overwrite)
    except FileExistsError as exc:
        parser.error(str(exc))
    examples = select_examples_hf(args.example_seed)
    write_compare_run_manifest(
        output,
        run_id=run_id,
        strategy=STRATEGY,
        spec=spec,
        model_id=MODEL_ID,
        model_revision=REVISION,
        data_source=parquet_path,
        split="test",
        instructions=INSTRUCTIONS,
        criteria=CRITERIA,
        input_format="title + newline + content",
        examples=examples,
        few_shot_instruction_suffix=FEW_SHOT_SUFFIX,
    )
    print(f"Results directory: {output}", flush=True)

    rows = _fetch_parquet_rows(parquet_path, selected)
    paired_examples = [(example["text"], example["label"]) for example in examples]
    approach_predictions: dict[str, list[int]] = {"julia_zero_shot": [], "julia_few_shot": []}
    truth: list[int] = []
    started = time.perf_counter()

    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "split",
                "row_id",
                "true_label",
                "approach",
                "predicted_label",
                "prediction",
                "seconds",
            ]
        )
        for index, row_id in enumerate(selected, 1):
            record = rows[row_id]
            label = int(record["label"])
            state = f"{record['title']}\n{record['content']}"
            truth.append(label)
            for approach in approach_predictions:
                row_started = time.perf_counter()
                if approach == "julia_zero_shot":
                    prediction = sem_filter(state, INSTRUCTIONS, CRITERIA)
                else:
                    prediction = sem_filter_few_shot(
                        state, INSTRUCTIONS, CRITERIA, paired_examples
                    )
                numeric = {"bad": 0, "good": 1}[prediction]
                approach_predictions[approach].append(numeric)
                writer.writerow(
                    [
                        "test",
                        row_id,
                        label,
                        approach,
                        numeric,
                        prediction,
                        time.perf_counter() - row_started,
                    ]
                )
                file.flush()
            if index % 25 == 0 or index == len(selected):
                print(f"Compared {index}/{len(selected)} reviews", flush=True)

    elapsed = time.perf_counter() - started
    metrics: dict[str, Any] = {}
    summary = []
    for approach, predicted in approach_predictions.items():
        report = classification_report(
            truth,
            predicted,
            labels=[0, 1],
            target_names=["bad", "good"],
            output_dict=True,
            zero_division=0,
        )
        scores = {
            "approach": approach,
            "samples": len(truth),
            "f1_macro": report["macro avg"]["f1-score"],
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "accuracy": accuracy_score(truth, predicted),
        }
        summary.append(scores)
        metrics[approach] = {
            **scores,
            "classification_report": report,
            "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    finalize_run(output, total_seconds=elapsed)
    index_path = refresh_strategy_index(STRATEGY)
    print("Approach              F1 macro   Precision macro   Recall macro   Accuracy")
    for row in summary:
        print(
            f"{row['approach']:21} {row['f1_macro']:.4f}     {row['precision_macro']:.4f}"
            f"            {row['recall_macro']:.4f}         {row['accuracy']:.4f}"
        )
    delta = summary[1]["f1_macro"] - summary[0]["f1_macro"]
    print(f"Few-shot minus zero-shot macro F1: {delta:+.4f}")
    print(f"Run id: {run_id}  (index: {index_path})")


if __name__ == "__main__":
    main()
