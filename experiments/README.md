# Experiment runs (scale to 100s of jobs)

All **outputs** from benchmark scripts go under **`data/benchmark_runs/`** (git-ignored).
**Inputs** (datasets) stay under **`data/proxy_benchmark/`** and **`data/Julia-1/`**.

## Directory layout

```
data/benchmark_runs/
  catalog.json                 # all strategies, all runs (for CSV export / dashboards)
  reports/                     # plots + catalog.csv
  logs/                        # optional tee logs from long jobs
  julia-1/
    index.json                 # runs for this strategy only
    runs/
      <run_id>/
        run.json               # metadata, status, prompt, seeds, artifact list
        metrics.json
        predictions.csv          # optional (--no-predictions for huge runs)
  typesafe-ai/                 # same shape when you add the next backend
    index.json
    runs/
      ...
```

## Run id convention

`{dataset}_{variant}_n{samples}_seed{seed}` optionally `_{tag}`

Examples:

- `amazon_polarity_zero_shot_n5000_seed42`
- `amazon_polarity_zero_shot_nfull_seed42` (`--samples 0`)
- `amazon_polarity_zero_shot_n200_seed42_ablation_v2` (`--tag ablation_v2`)

Compare runs: `amazon_polarity_zero_vs_few_shot_n200_seed42_ex123`

## Workflow

```bash
# 1) Run an experiment (refuses to clobber unless --overwrite)
uv run python scripts/evaluate_julia.py --samples 5000 --seed 42
uv run python scripts/evaluate_julia.py --samples 0 --seed 42 --no-predictions   # full 400K

# 2) Optional disambiguation when re-trying the same knobs
uv run python scripts/evaluate_julia.py --samples 5000 --seed 42 --tag retry1 --overwrite

# 3) Refresh indexes after manual edits or bulk copies
uv run python scripts/list_experiment_runs.py --refresh-all

# 4) Inspect
uv run python scripts/list_experiment_runs.py              # full catalog
uv run python scripts/list_experiment_runs.py --strategy julia-1

# 5) Export for Sheets / pandas
uv run python scripts/list_experiment_runs.py --export-csv default

# 6) Plot
uv run python scripts/plot_julia_experiments.py --strategy julia-1

## Clean and re-run

```bash
# Preview
uv run python scripts/clean_experiment_runs.py --dry-run --all
uv run python scripts/clean_experiment_runs.py --dry-run --strategy julia-1
uv run python scripts/clean_experiment_runs.py --dry-run --strategy julia-1 \\
  --run-id amazon_polarity_zero_shot_n200_seed42

# Delete (then re-run evaluate/compare scripts)
uv run python scripts/clean_experiment_runs.py --yes --strategy julia-1
uv run python scripts/clean_experiment_runs.py --yes --all
```

`clean_experiment_runs.py` only removes **`data/benchmark_runs/`** (and legacy
`data/julia_evaluations/` if present). It does **not** delete datasets or Julia weights.
```

## `run.json` lifecycle

| Field | Meaning |
|-------|---------|
| `status` | `running` → `completed` (or patch to `failed` if you abort) |
| `started_at` / `finished_at` | ISO timestamps |
| `artifacts` | Relative filenames inside the run directory |

## Adding TypeSafe AI

1. Pick strategy key: `typesafe-ai`
2. Write the same three artifacts under `data/benchmark_runs/typesafe-ai/runs/<run_id>/`
3. Call `refresh_strategy_index("typesafe-ai")` at end of your script
4. Runs appear automatically in `catalog.json` and `reports/catalog.csv`

## Committed vs local

| Committed | Local only |
|-----------|------------|
| `experiments/README.md`, scripts, `src/paretoscan/experiment_runs.py` | Everything under `data/benchmark_runs/` |
| Small smoke `scripts/*.out.txt` (optional) | `reports/`, `logs/`, predictions |
