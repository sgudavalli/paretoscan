"""Train logistic regression on sentence embeddings (proxy approximator).

Holds out the same test rows used by evaluate_proxy_lr.py (--eval-samples / --eval-seed).

Run:
  uv run python scripts/train_proxy_lr.py
  uv run python scripts/train_proxy_lr.py --embed-model sentence-transformers/all-MiniLM-L6-v2 \\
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

from paretoscan.eval_sampling import train_row_ids_excluding_eval
from paretoscan.proxy_embeddings import DEFAULT_EMBED_MODEL, embed_texts
from paretoscan.proxy_lr_filter import default_model_dir

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_PARQUET = DATA_DIR / "proxy_benchmark/amazon_polarity/data.parquet"


def _fetch_rows(path: Path, row_ids: list[int]) -> list[tuple[int, int, str]]:
    need = set(row_ids)
    found: dict[int, tuple[int, str]] = {}
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=10_000,
        columns=["label", "title", "content"],
    ):
        for index in range(batch.num_rows):
            row_id = offset + index
            if row_id in need:
                record = batch.slice(index, 1).to_pylist()[0]
                text = f"{record['title']}\n{record['content']}"
                found[row_id] = (int(record["label"]), text)
        offset += batch.num_rows
        if len(found) == len(need):
            break
    missing = need - found.keys()
    if missing:
        raise RuntimeError(f"Missing row ids: {sorted(missing)[:5]}")
    return [(row_id, found[row_id][0], found[row_id][1]) for row_id in row_ids]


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

    row_count = pq.ParquetFile(parquet).metadata.num_rows
    train_ids, eval_ids = train_row_ids_excluding_eval(
        row_count=row_count,
        train_samples=args.train_samples,
        train_seed=args.train_seed,
        eval_sample_size=args.eval_samples,
        eval_seed=args.eval_seed,
    )
    print(f"Training rows: {len(train_ids)}  (held-out eval pool: {len(eval_ids)} ids)", flush=True)
    rows = _fetch_rows(parquet, train_ids)
    texts = [text for _, _, text in rows]
    labels = [label for _, label, _ in rows]

    print(f"Embedding with {args.embed_model}...", flush=True)
    features = embed_texts(args.embed_model, texts, batch_size=args.batch_size)
    clf = LogisticRegression(max_iter=2000, random_state=args.train_seed)
    clf.fit(features, labels)
    train_acc = accuracy_score(labels, clf.predict(features))
    print(f"Train accuracy (same rows): {train_acc:.4f}", flush=True)

    out_dir = default_model_dir(args.embed_model)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        parser.error(f"{out_dir} exists; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "classifier.joblib")
    manifest: dict[str, Any] = {
        "embed_model": args.embed_model,
        "classifier": "sklearn.linear_model.LogisticRegression",
        "label_names": ["bad", "good"],
        "label_encoding": {"bad": 0, "good": 1},
        "parquet_source": str(parquet),
        "train_samples": len(train_ids),
        "train_seed": args.train_seed,
        "eval_holdout_samples": args.eval_samples,
        "eval_holdout_seed": args.eval_seed,
        "trained_at": datetime.now(UTC).isoformat(),
        "train_accuracy_in_sample": train_acc,
        "input_format": "title + newline + content",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved classifier: {out_dir}", flush=True)
    print(classification_report(labels, clf.predict(features), target_names=["bad", "good"]))


if __name__ == "__main__":
    main()
