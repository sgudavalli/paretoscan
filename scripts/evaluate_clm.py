"""Evaluate Contrastive-LM (local clm-serve) on Amazon Polarity test labels.

Prerequisites (Option 2 local stack):
  Terminal A: uv run --with transformers python scripts/clm_local_embed_server.py --port 8094
  Terminal B: export CLM_EMB_URL=http://127.0.0.1:8094/v1/embeddings CLM_EMB_MODEL=qwen3-8b
              uv run --with contrastive-lm clm-serve --port 8700 --emb-url "$CLM_EMB_URL" \\
                --emb-model qwen3-8b --no-ui

Run: uv run --with contrastive-lm python scripts/evaluate_clm.py --samples 200 --seed 42
Saves under data/benchmark_runs/contrastive-lm/runs/<run_id>/.
"""

import argparse
import csv
import json
import os
import random
import sqlite3
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from paretoscan.benchmark_workloads import (
    parquet_row_count,
    selected_row_ids,
    workload_for_parquet,
    workload_for_slug,
)
from paretoscan.eval_runner import base_metrics_payload, run_labeled_eval_loop
from paretoscan.benchmark_cost import run_cost_block
from paretoscan.clm_filter import (
    MODEL_ID,
    REVISION,
    reset_usage,
    sem_filter,
    server_healthy,
    usage_totals,
)
from paretoscan.experiment_runs import (
    finalize_run,
    patch_run_manifest,
    prepare_run_directory,
    refresh_strategy_index,
    spec_from_eval_args,
    write_run_manifest,
)
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv
from paretoscan.strategy_registry import get_strategy

STRATEGY = "contrastive-lm"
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


def _clm_stack_help() -> str:
    return (
        "CLM server is not healthy. Start the local stack:\n"
        "  1) uv run --with transformers python scripts/clm_local_embed_server.py --port 8094\n"
        "  2) CLM_EMB_URL=http://127.0.0.1:8094/v1/embeddings CLM_EMB_MODEL=qwen3-8b "
        "uv run --with contrastive-lm clm-serve --port 8700 "
        "--emb-url $CLM_EMB_URL --emb-model qwen3-8b --no-ui\n"
        "Optional: CLM_BASE_URL (default http://127.0.0.1:8700). See experiments/RUNBOOK.md."
    )


def main() -> None:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PROXY_PARQUET,
        help=f"Test parquet (default: {DEFAULT_PROXY_PARQUET})",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional: read test rows from amazon_polarity.sqlite instead of parquet",
    )
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None, help="Optional suffix for run_id.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip predictions.csv (metrics only; use for large full-split runs).",
    )
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if not server_healthy():
        parser.error(_clm_stack_help())

    if args.db is not None:
        db_path = args.db.resolve()
        parquet_path = None
    else:
        parquet_path = args.parquet.resolve()
        db_path = None

    if parquet_path is not None:
        if not parquet_path.is_file():
            parser.error(
                f"Parquet not found: {parquet_path}. "
                "Run: uv run python scripts/download_proxy_benchmark_datasets.py "
                "--only amazon_polarity"
            )
        workload = workload_for_parquet(parquet_path)
        row_count = parquet_row_count(parquet_path)
        manifest = parquet_path.parent / "manifest.json"
        metadata: Any = (
            json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
        )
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

    reset_usage()
    write_run_manifest(
        output,
        run_id=run_id,
        strategy=STRATEGY,
        spec=spec,
        model_id=MODEL_ID,
        model_revision=REVISION,
        data_source=Path(data_source),
        split="test",
        instructions=workload.instructions,
        criteria=workload.criteria,
        input_format=workload.input_format,
        save_predictions=not args.no_predictions,
        integration="clm_system_one",
        engine="local_clm_serve",
    )
    patch_run_manifest(
        output,
        clm_base_url=os.environ.get("CLM_BASE_URL", "http://127.0.0.1:8700"),
        clm_emb_url=os.environ.get("CLM_EMB_URL"),
        clm_emb_model=os.environ.get("CLM_EMB_MODEL"),
    )
    if parquet_path is not None:
        truth, predictions, elapsed = run_labeled_eval_loop(
            workload=workload,
            parquet_path=parquet_path,
            selected=selected,
            predict=lambda state: sem_filter(state, workload.instructions, workload.criteria),
            output_dir=output,
            save_predictions=not args.no_predictions,
        )
    else:
        truth, predictions = [], []
        started = time.perf_counter()
        prediction_file = None if args.no_predictions else (output / "predictions.csv")
        csv_context = (
            open(prediction_file, "w", newline="") if prediction_file else nullcontext()
        )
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
            for index, (row_id, label, title, review) in enumerate(
                _iter_evaluation_rows(
                    use_parquet=None,
                    db_path=db_path,
                    selected=selected,
                ),
                1,
            ):
                row_started = time.perf_counter()
                prediction = sem_filter(
                    f"{title}\n{review}", workload.instructions, workload.criteria
                )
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
                if index % 25 == 0 or index == len(selected):
                    print(f"Evaluated {index}/{len(selected)} reviews", flush=True)
        elapsed = time.perf_counter() - started
    totals = usage_totals()
    clm_usage = {
        "billing_units": totals.billing_units,
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "api_requests": totals.api_requests,
    }
    metrics = base_metrics_payload(
        workload=workload,
        truth=truth,
        predictions=predictions,
        elapsed=elapsed,
        seed=args.seed,
        metadata=metadata,
        data_source=data_source,
        extra={
            "model": MODEL_ID,
            "model_revision": REVISION,
            "resolved_model": totals.last_model,
            "clm_usage": clm_usage,
            "cost": run_cost_block(
                wall_seconds=elapsed,
                sample_size=len(truth),
                api_input_tokens=0,
            ),
        },
    )
    taxonomy = STRATEGY_DEF.taxonomy_payload(
        model_id=MODEL_ID,
        model_revision=REVISION,
        resolved_model=totals.last_model,
    )
    metrics["model_taxonomy"] = taxonomy
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    finalize_run(
        output,
        total_seconds_including_model_load=elapsed,
        reviews_per_second_including_model_load=len(truth) / elapsed if elapsed else 0,
        resolved_model=totals.last_model,
        clm_usage=clm_usage,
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
    print(f"CLM usage: {clm_usage}")
    print(f"Cost (USD): {metrics['cost']}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Saved predictions and metrics: {output}")
    print(f"Run id: {run_id}  (index: {index_path})", flush=True)


if __name__ == "__main__":
    main()
