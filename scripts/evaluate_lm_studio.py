"""Evaluate LM Studio chat (Qwen) per-row on Amazon Polarity.

Requires LM Studio local server with a loaded Qwen chat model.
Set in `.env` (see `.env.example`):
  LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
  LM_STUDIO_MODEL=qwen/qwen3.8-27b

Run: uv run python scripts/evaluate_lm_studio.py --samples 5000 --seed 42
Saves under data/benchmark_runs/lm-studio-qwen/runs/<run_id>/.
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
from paretoscan.experiment_runs import (
    finalize_run,
    patch_run_manifest,
    prepare_run_directory,
    refresh_strategy_index,
    spec_from_eval_args,
    write_run_manifest,
)
from paretoscan.lm_studio_filter import (
    DEFAULT_MODEL,
    REVISION,
    invalid_label_fallbacks,
    reset_usage,
    sem_filter,
    server_healthy,
    usage_totals,
)
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv
from paretoscan.strategy_registry import get_strategy

STRATEGY = "lm-studio-qwen"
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


def _lm_help() -> str:
    return (
        "LM Studio is not ready for chat on LM_STUDIO_MODEL. "
        "Load Qwen3 8B (4-bit) in LM Studio, start the server, set in .env:\n"
        "  LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1\n"
        "  LM_STUDIO_MODEL=qwen/qwen3-8b\n"
        "  LM_STUDIO_DISABLE_THINKING=1\n"
        "Use the exact id from GET /v1/models (not qwen3-8b if metadata errors). "
        "Set Inference → Reasoning effort → none in LM Studio."
    )


def main() -> None:
    load_repo_dotenv()
    model_id = os.environ.get("LM_STUDIO_MODEL", DEFAULT_MODEL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PROXY_PARQUET)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-predictions", action="store_true")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if not server_healthy():
        parser.error(_lm_help())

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
        ds_manifest = parquet_path.parent / "manifest.json"
        metadata: Any = None
        if ds_manifest.is_file():
            metadata = json.loads(ds_manifest.read_text(encoding="utf-8"))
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
        model_id=model_id,
        model_revision=REVISION,
        data_source=Path(data_source),
        split="test",
        instructions=workload.instructions,
        criteria=workload.criteria,
        input_format=workload.input_format,
        save_predictions=not args.no_predictions,
        integration="lm_studio_chat_completions",
        engine="lm_studio_local",
    )
    patch_run_manifest(
        output,
        lm_studio_base_url=os.environ.get("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        lm_studio_model=model_id,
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
    lm_usage = {
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "api_requests": totals.api_requests,
        "invalid_label_fallbacks": invalid_label_fallbacks(),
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
            "model": model_id,
            "model_revision": REVISION,
            "resolved_model": totals.last_model,
            "lm_studio_usage": lm_usage,
            "cost": run_cost_block(
                wall_seconds=elapsed,
                sample_size=len(truth),
                api_input_tokens=0,
            ),
        },
    )
    taxonomy = STRATEGY_DEF.taxonomy_payload(
        model_id=model_id,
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
        lm_studio_usage=lm_usage,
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
    print(f"LM Studio usage: {lm_usage}")
    if lm_usage["invalid_label_fallbacks"]:
        print(
            f"Warning: {lm_usage['invalid_label_fallbacks']} rows used fallback label "
            "'bad' after invalid model replies (e.g. Mixed).",
            flush=True,
        )
    print(f"Cost (USD): {metrics['cost']}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Saved predictions and metrics: {output}")
    print(f"Run id: {run_id}  (index: {index_path})", flush=True)


if __name__ == "__main__":
    main()
