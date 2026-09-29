"""Train logistic regression on sentence embeddings (proxy approximator).

Holds out the same test rows used by evaluate_proxy_lr.py (--eval-samples / --eval-seed).

Run:
  uv run python scripts/train_proxy_lr.py
  uv run python scripts/train_proxy_lr.py --parquet data/proxy_benchmark/banking77/data.parquet \\
    --train-samples 10000 --train-seed 123
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from paretoscan.benchmark_workloads import fetch_parquet_rows, workload_for_parquet
from paretoscan.eval_sampling import train_row_ids_excluding_eval
from paretoscan.experiment_runs import spec_from_parquet_path
from paretoscan.proxy_embeddings import DEFAULT_EMBED_MODEL, embed_texts
from paretoscan.proxy_lr_filter import default_model_dir

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_PARQUET = DATA_DIR / "proxy_benchmark/amazon_polarity/data.parquet"


def _fetch_rows(
    workload: Any, path: Path, row_ids: list[int]
) -> list[tuple[int, int, str]]:
    rows = fetch_parquet_rows(workload, path, row_ids)
    return [
        (row_id, workload.label_id(rows[row_id]), workload.state_text(rows[row_id]))
        for row_id in row_ids
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--train-samples", type=int, default=10_000)
    parser.add_argument("--train-seed", type=int, default=123)
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=5000,
        help="Hold out the eval script's default test sample (disjoint from train).",
    )
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    parquet = args.parquet.resolve()
    if not parquet.is_file():
        parser.error(f"Parquet not found: {parquet}")

    workload = workload_for_parquet(parquet)
    dataset_slug = spec_from_parquet_path(parquet)
    row_count = pq.ParquetFile(parquet).metadata.num_rows
    train_ids, eval_ids = train_row_ids_excluding_eval(
        row_count=row_count,
        train_samples=args.train_samples,
        train_seed=args.train_seed,
        eval_sample_size=args.eval_samples,
        eval_seed=args.eval_seed,
    )
    print(f"Training rows: {len(train_ids)}  (held-out eval pool: {len(eval_ids)} ids)", flush=True)
    rows = _fetch_rows(workload, parquet, train_ids)
    texts = [text for _, _, text in rows]
    labels = [label for _, label, _ in rows]

    print(f"Embedding with {args.embed_model}...", flush=True)
    features = embed_texts(args.embed_model, texts, batch_size=args.batch_size)
    clf = LogisticRegression(max_iter=2000, random_state=args.train_seed)
    clf.fit(features, labels)
    train_acc = accuracy_score(labels, clf.predict(features))
    print(f"Train accuracy (same rows): {train_acc:.4f}", flush=True)

    out_dir = default_model_dir(args.embed_model, dataset_slug=dataset_slug)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        parser.error(f"{out_dir} exists; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "classifier.joblib")
    class_names = list(workload.class_names)
    manifest: dict[str, Any] = {
        "embed_model": args.embed_model,
        "classifier": "sklearn.linear_model.LogisticRegression",
        "class_names": class_names,
        "label_names": class_names,
        "dataset_slug": dataset_slug,
        "parquet_source": str(parquet),
        "train_samples": len(train_ids),
        "train_seed": args.train_seed,
        "eval_holdout_samples": args.eval_samples,
        "eval_holdout_seed": args.eval_seed,
        "trained_at": datetime.now(UTC).isoformat(),
        "train_accuracy_in_sample": train_acc,
        "input_format": workload.input_format,
        "instructions": workload.instructions,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved classifier: {out_dir}", flush=True)
    print(
        classification_report(
            labels,
            clf.predict(features),
            target_names=class_names if len(class_names) <= 20 else None,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
