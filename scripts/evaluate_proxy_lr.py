"""Evaluate embedding + logistic-regression proxy on Amazon Polarity.

Train first:
  uv run python scripts/train_proxy_lr.py

Run: uv run python scripts/evaluate_proxy_lr.py --samples 5000 --seed 42
Saves under data/benchmark_runs/proxy-lr/runs/<run_id>/.
"""

import argparse
import csv
import json
import random
import sqlite3
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from paretoscan.benchmark_cost import run_cost_block
from paretoscan.benchmark_workloads import (
    classification_metrics,
    iter_evaluation_rows,
    metrics_prompt_block,
    parquet_row_count,
    selected_row_ids,
    workload_for_parquet,
    workload_for_slug,
)
from paretoscan.experiment_runs import (
    finalize_run,
    patch_run_manifest,
    prepare_run_directory,
    refresh_strategy_index,
    spec_from_eval_args,
    spec_from_parquet_path,
    write_run_manifest,
)
from paretoscan.proxy_lr_filter import (
    REVISION,
    default_model_dir,
    manifest,
    predict_labels,
    set_model_dir,
)
from paretoscan.strategy_registry import get_strategy

STRATEGY = "proxy-lr"
STRATEGY_DEF = get_strategy(STRATEGY)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_PROXY_PARQUET = DATA_DIR / "proxy_benchmark/amazon_polarity/data.parquet"
INSTRUCTIONS = "Is the customer review good or bad?"
CRITERIA = {"good": "Positive review", "bad": "Negative review"}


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
                record = batch.slice(index, 1).to_pylist()[0]
                found[row_id] = record
        offset += batch.num_rows
        if len(found) == len(need):
            break
    missing = need - found.keys()
    if missing:
        raise RuntimeError(f"Missing row ids in parquet: {sorted(missing)[:5]}")
    return found


def _iter_evaluation_rows(
    *,
    use_parquet: Path | None,
    db_path: Path | None,
    selected: list[int],
) -> Iterator[tuple[int, int, str, str]]:
    if use_parquet is not None:
        rows = _fetch_parquet_rows(use_parquet, selected)
        for row_id in selected:
            record = rows[row_id]
            yield row_id, int(record["label"]), record["title"], record["content"]
        return
    assert db_path is not None
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for row_id in selected:
            label, title, review = connection.execute(
                "SELECT label, title, customer_review FROM reviews "
                "WHERE split='test' AND row_id=?",
                (row_id,),
            ).fetchone()
            yield row_id, label, title, review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PROXY_PARQUET)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Directory with manifest.json + classifier.joblib (default: data/proxy_models/...).",
    )
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-predictions", action="store_true")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if args.model_dir is not None:
        set_model_dir(args.model_dir.resolve())
    elif args.db is None:
        slug = spec_from_parquet_path(args.parquet.resolve())
        set_model_dir(default_model_dir(dataset_slug=slug))
    try:
        meta = manifest()
    except FileNotFoundError as exc:
        parser.error(str(exc))
    embed_model = str(meta.get("embed_model", "unknown"))
    model_id = embed_model
    if args.db is not None:
        db_path = args.db.resolve()
        parquet_path = None
    else:
        parquet_path = args.parquet.resolve()
        db_path = None

    if parquet_path is not None:
        if not parquet_path.is_file():
            parser.error(f"Parquet not found: {parquet_path}")
        workload = workload_for_parquet(parquet_path)
        row_count = parquet_row_count(parquet_path)
        manifest_path = parquet_path.parent / "manifest.json"
        metadata: Any = None
        if manifest_path.is_file():
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_source = str(parquet_path)
    else:
        assert db_path is not None
        workload = workload_for_slug("amazon_polarity")
        with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as connection:
            row_count = connection.execute(
                "SELECT COUNT(*) FROM reviews WHERE split = 'test'"
            ).fetchone()[0]
            metadata = connection.execute("SELECT * FROM dataset_metadata").fetchall()
        data_source = str(db_path)

    if row_count == 0 or (args.samples and args.samples > row_count):
        parser.error(f"Requested {args.samples} samples; data contains {row_count} test rows")
    if parquet_path is not None:
        selected = selected_row_ids(
            row_count=row_count, sample_size=args.samples, seed=args.seed
        )
    else:
        ids = list(range(row_count))
        selected = (
            sorted(random.Random(args.seed).sample(ids, args.samples))
            if args.samples
            else ids
        )

    spec = spec_from_eval_args(
        parquet_path=parquet_path,
        sample_size=len(selected),
        seed=args.seed,
        tag=args.tag,
    )
    run_id = spec.run_id()
    try:
        output = prepare_run_directory(STRATEGY, run_id, overwrite=args.overwrite)
    except FileExistsError as exc:
        parser.error(str(exc))

    write_run_manifest(
        output,
        run_id=run_id,
        strategy=STRATEGY,
        spec=spec,
        model_id=model_id,
        model_revision=REVISION,
        data_source=Path(data_source),
        split="test",
        instructions=workload.instructions,
        criteria=workload.criteria,
        input_format=workload.input_format,
        save_predictions=not args.no_predictions,
        integration="proxy_lr_sem_filter",
        engine="local_cpu_embeddings",
    )
    patch_run_manifest(
        output,
        proxy_manifest=meta,
        proxy_model_dir=str(args.model_dir) if args.model_dir else None,
    )

    truth, predictions = [], []
    started = time.perf_counter()
    batch_size = 64
    row_buffer: list[tuple[int, int, str]] = []
    prediction_file = None if args.no_predictions else (output / "predictions.csv")
    csv_context = (
        open(prediction_file, "w", newline="") if prediction_file else nullcontext()
    )

    def flush_batch(csv_writer, file) -> None:
        nonlocal row_buffer
        if not row_buffer:
            return
        texts = [state for _, _, state in row_buffer]
        batch_started = time.perf_counter()
        labels_out = predict_labels(texts, batch_size=batch_size)
        per_row = (time.perf_counter() - batch_started) / len(row_buffer)
        for (row_id, label, _), prediction in zip(row_buffer, labels_out, strict=True):
            predicted_label = workload.label_id_for_prediction(prediction)
            truth.append(label)
            predictions.append(predicted_label)
            if csv_writer:
                csv_writer.writerow(
                    [
                        "test",
                        row_id,
                        label,
                        predicted_label,
                        prediction,
                        label == predicted_label,
                        per_row,
                    ]
                )
        if file:
            file.flush()
        row_buffer = []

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
        total = len(selected)

        def _rows() -> Any:
            if parquet_path is not None:
                yield from iter_evaluation_rows(workload, parquet_path, selected)
                return
            for row_id, label, title, review in _iter_evaluation_rows(
                use_parquet=None,
                db_path=db_path,
                selected=selected,
            ):
                yield row_id, label, f"{title}\n{review}"

        for index, (row_id, label, state) in enumerate(_rows(), 1):
            row_buffer.append((row_id, label, state))
            if len(row_buffer) >= batch_size:
                flush_batch(writer, file)
            if index % 25 == 0 or index == total:
                print(f"Evaluated {index}/{total} reviews", flush=True)
        flush_batch(writer, file)
    elapsed = time.perf_counter() - started
    scored = classification_metrics(workload, truth, predictions)
    taxonomy = STRATEGY_DEF.taxonomy_payload(model_id=model_id, model_revision=REVISION)
    metrics = {
        "model": model_id,
        "model_revision": REVISION,
        "model_taxonomy": taxonomy,
        "proxy_manifest": meta,
        "dataset_metadata": metadata,
        "data_source": data_source,
        "split": "test",
        "sample_size": len(truth),
        "seed": args.seed,
        "sampling": "uniform without replacement; 0 samples means full split",
        **metrics_prompt_block(workload),
        **scored,
        "total_seconds_including_model_load": elapsed,
        "reviews_per_second_including_model_load": len(truth) / elapsed if elapsed else 0,
        "cost": run_cost_block(
            wall_seconds=elapsed,
            sample_size=len(truth),
            api_input_tokens=0,
        ),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    finalize_run(
        output,
        total_seconds_including_model_load=elapsed,
        reviews_per_second_including_model_load=len(truth) / elapsed if elapsed else 0,
        cost=metrics["cost"],
        model_taxonomy=taxonomy,
    )
    index_path = refresh_strategy_index(STRATEGY)
    labels = list(range(workload.num_classes))
    print(
        classification_report(
            truth,
            predictions,
            labels=labels,
            target_names=list(workload.class_names),
            digits=4,
            zero_division=0,
        )
    )
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Cost (USD): {metrics['cost']}")
    print(f"Elapsed including model load: {elapsed:.2f}s")
    print(f"Saved predictions and metrics: {output}")
    print(f"Run id: {run_id}  (index: {index_path})", flush=True)


if __name__ == "__main__":
    main()
