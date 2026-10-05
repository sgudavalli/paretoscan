"""Download Amazon Polarity into SQLite (standalone request; no Kanban task).

Run: uv run python scripts/demos/amazon_polarity_sqlite.py --classify 10
Defaults to both complete splits. Downloads and SQLite stay in git-ignored data/.
Use --split test for just the test split; --classify N checks N test rows with Julia.
Source: https://huggingface.co/datasets/fancyzhx/amazon_polarity
"""

import argparse
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from paretoscan.experiment_runs import REPO_ROOT

DATASET_ID = "fancyzhx/amazon_polarity"
REVISION = "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289"
DATA_DIR = REPO_ROOT / "data"
EXPECTED = {"train": 3_600_000, "test": 400_000}


def import_split(connection: sqlite3.Connection, directory: Path, split: str) -> None:
    """Import batches with stable source row IDs, allowing safe reruns."""
    files = sorted((directory / "amazon_polarity").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No downloaded Parquet files for {split}")
    row_id = 0
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=10_000):
            records = batch.to_pylist()
            with connection:
                connection.executemany(
                    """INSERT INTO reviews
                    (split, row_id, label, title, customer_review)
                    VALUES (?, ?, ?, ?, ?) ON CONFLICT(split, row_id) DO NOTHING""",
                    (
                        (
                            split,
                            row_id + offset,
                            record["label"],
                            record["title"],
                            record["content"],
                        )
                        for offset, record in enumerate(records)
                    ),
                )
            row_id += len(records)
        print(f"{split}: processed {row_id:,} rows", flush=True)
    count = connection.execute("SELECT COUNT(*) FROM reviews WHERE split = ?", (split,)).fetchone()[
        0
    ]
    if row_id != EXPECTED[split] or count != EXPECTED[split]:
        raise RuntimeError(f"Unexpected {split} row counts: source={row_id}, SQLite={count}")


def classify_sample(connection: sqlite3.Connection, count: int, split: str) -> None:
    """Run Julia on a bounded sample, keeping ground-truth labels separate."""
    from paretoscan.julia_filter import sem_filter

    connection.create_function("sem_filter", 3, sem_filter)
    # Materialize the sample first so inference never scans the whole dataset.
    connection.execute(
        """CREATE TEMP TABLE sample AS
        SELECT * FROM reviews WHERE split = ? ORDER BY row_id LIMIT ?""",
        (split, count),
    )
    rows = connection.execute(
        """SELECT row_id, label,
        sem_filter(title || char(10) || customer_review,
                   'Is the customer review good or bad?',
                   '{"good": "Positive review", "bad": "Negative review"}')
        FROM sample ORDER BY row_id"""
    ).fetchall()
    correct = 0
    for row_id, label, prediction in rows:
        expected = "good" if label == 1 else "bad"
        correct += prediction == expected
        print(f"{split}/{row_id}: expected={expected}, Julia={prediction}", flush=True)
    print(f"Julia sample agreement: {correct}/{len(rows)} (small smoke test, not a benchmark)")


def main() -> None:
    """Download, import, verify counts, and optionally classify a small sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DATA_DIR / "amazon_polarity.sqlite")
    parser.add_argument("--split", choices=["all", "train", "test"], default="all")
    parser.add_argument("--classify", type=int, default=0, metavar="N")
    args = parser.parse_args()
    if args.classify < 0:
        parser.error("--classify must be nonnegative")
    splits = ["train", "test"] if args.split == "all" else [args.split]
    directory = Path(
        snapshot_download(
            DATASET_ID,
            repo_type="dataset",
            revision=REVISION,
            local_dir=DATA_DIR / "amazon_polarity_download",
            allow_patterns=[f"amazon_polarity/{split}-*.parquet" for split in splits],
        )
    )
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS dataset_metadata (
            dataset_id TEXT PRIMARY KEY, revision TEXT NOT NULL)""")
        metadata = connection.execute("SELECT * FROM dataset_metadata").fetchall()
        if metadata and metadata != [(DATASET_ID, REVISION)]:
            raise ValueError("Database belongs to a different dataset/revision; use another --db.")
        connection.execute(
            "INSERT OR IGNORE INTO dataset_metadata VALUES (?, ?)", (DATASET_ID, REVISION)
        )
        connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
            split TEXT NOT NULL CHECK(split IN ('train', 'test')),
            row_id INTEGER NOT NULL,
            label INTEGER NOT NULL CHECK(label IN (0, 1)),
            title TEXT NOT NULL,
            customer_review TEXT NOT NULL,
            PRIMARY KEY (split, row_id)
        ) WITHOUT ROWID""")
        connection.commit()
        for split in splits:
            import_split(connection, directory, split)
        if args.classify:
            classify_sample(connection, args.classify, "test" if "test" in splits else "train")
        print(f"Database: {args.db.resolve()}")
        for split, label, count in connection.execute(
            "SELECT split, label, COUNT(*) FROM reviews GROUP BY split, label ORDER BY split, label"
        ):
            print(f"{split}: {'positive' if label else 'negative'} = {count:,}")
        print(
            f"Total reviews: {connection.execute('SELECT COUNT(*) FROM reviews').fetchone()[0]:,}"
        )


if __name__ == "__main__":
    main()
