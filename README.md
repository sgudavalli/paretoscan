# paretoscan

Research/experimentation project managed with [uv](https://docs.astral.sh/uv/).

See [CODING_STANDARDS.md](./CODING_STANDARDS.md) for how work here is
organized. **Agents / OLAP runs (start here):** [AGENTS.md](./AGENTS.md). **Local Julia/proxy evals:** [experiments/RUNBOOK.md](./experiments/RUNBOOK.md).

## Quick start

```bash
uv sync                        # install/sync the environment
uv run jupyter lab             # work on notebooks
uv run ruff check .            # lint
uv run ruff format .           # format
uv run pytest                  # run tests
```

## Julia-1 hello world

```bash
uv sync
uv run python scripts/demos/julia_hello_world.py
uv run python scripts/demos/julia_hello_world.py "Goodbye!"
```

[Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) selects among supplied
choices. This example classifies a message as a greeting, farewell, or question
on CPU. Download weights once into git-ignored `data/Julia-1` (about 551 MiB);
`sem_filter` loads from disk only and does not fetch from the Hub at inference time.

## Reusable Julia classification and SQL

```python
from paretoscan.julia_filter import sem_filter

label = sem_filter(
    state="Excellent product, I love it!",
    instructions="Is the customer review good or bad?",
    criteria={"good": "Positive review", "bad": "Negative review"},
)
```

The function returns a label, loads Julia once per process, and runs on CPU.
Criteria may also be a list such as `["good", "bad"]`. For SQL, pass criteria
as JSON text. NULL review text returns NULL; inference errors fail the query.

For a Python SQLite connection, register the function before querying:

```python
connection.create_function("sem_filter", 3, sem_filter)
rows = connection.execute("""
    SELECT * FROM reviews
    WHERE sem_filter(customer_review, 'Is the review good or bad?',
                     '{"good": "Positive review", "bad": "Negative review"}') = 'good'
""").fetchall()
```

Run the complete sample: `uv run python scripts/demos/julia_reviews_sql.py`.
This example uses an in-memory SQLite table; other databases need their own
Python UDF registration or application-side calls to `sem_filter`.
The SQL example performs inference per evaluated row, so large scans may be slow.

## Amazon Polarity in SQLite

```bash
uv sync
uv run python scripts/demos/amazon_polarity_sqlite.py --classify 10
```

Downloads the pinned `fancyzhx/amazon_polarity` dataset and imports all 4 million
reviews into `data/amazon_polarity.sqlite`. The `reviews` table contains `split`,
`row_id` (zero-based within each split), `label` (0 = negative, 1 = positive),
`title`, and `customer_review`. Both the downloads and database are git-ignored.
Reruns skip existing rows; interrupted imports can be resumed with the same command.

Use `--split test` to import only the 400,000 test reviews, or `--db PATH` for a
different database path. `--classify 10` runs the Julia SQL function on only the
first 10 test reviews and reports agreement with the dataset labels. Omit it to
only download and import. The complete download is about 1.15 GB, with additional
disk space needed for SQLite. Ground-truth labels remain separate from predictions.

## Evaluate Julia labels

```bash
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42
```

Samples test reviews uniformly without replacement, using a fixed seed. Julia
sees the title and review text; ground-truth labels are used only for scoring.
Reports per-class precision, recall, F1 and support, overall accuracy, macro and
weighted averages, a confusion matrix, and elapsed time including model loading.
Precision measures how often a predicted class is correct; recall measures how
many actual members of that class were found. F1 balances precision and recall.
Macro averages weight both classes equally; weighted averages use class support.
Undefined precision/recall/F1 values are reported as zero.

Each run saves `predictions.csv` and `metrics.json` under
`data/benchmark_runs/julia-1/<run_id>/` (see `experiments/README.md`). A stable
`run_id` like `amazon_polarity_zero_shot_n5000_seed42` replaces timestamp folders.
List runs with `uv run python scripts/catalog/list_experiment_runs.py --strategy julia-1`.
Compare runs visually with `uv run python scripts/catalog/plot_julia_experiments.py` (PNG under
`data/benchmark_runs/reports/`). Export all runs: `uv run python scripts/catalog/list_experiment_runs.py --export-csv default`.
Inference errors stop the run; partial predictions may remain and metrics are not
finalized until completion. Use `--samples 0` for the full test split (400,000
inferences). Small-sample scores are estimates, not full-dataset results.

## Layout

```
src/paretoscan/   # reusable code imported by notebooks
experiments/      # committed layout docs for benchmark_runs/
notebooks/<topic-slug>/   # one directory per experiment/replication
tests/                    # pytest tests for src/
data/                     # git-ignored — local datasets/artifacts only
```
