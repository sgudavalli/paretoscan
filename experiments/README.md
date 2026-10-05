# Experiment runs (scale to 100s of jobs)

**OLAP / Terraform / `.env`:** [AGENTS.md](../AGENTS.md) and [paretoscan-infra/AGENTS.md](../../paretoscan-infra/AGENTS.md). This file is **`benchmark_runs/` layout** only.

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
  typesafe-ai/                 # Jev API via evaluate_typesafe.py
    index.json
    runs/
      ...
  contrastive-lm/              # local clm-serve via evaluate_clm.py
    index.json
    runs/
      ...
  proxy-lr/                    # embedding + logistic regression (evaluate_proxy_lr.py)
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
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42
uv run python scripts/eval/evaluate_julia.py --samples 0 --seed 42 --no-predictions   # full 400K

# 2) Optional disambiguation when re-trying the same knobs
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42 --tag retry1 --overwrite

# 3) Refresh indexes after manual edits or bulk copies
uv run python scripts/catalog/list_experiment_runs.py --refresh-all

# 4) Inspect
uv run python scripts/catalog/list_experiment_runs.py              # full catalog
uv run python scripts/catalog/list_experiment_runs.py --strategy julia-1

# 5) Export for Sheets / pandas
uv run python scripts/catalog/list_experiment_runs.py --export-csv default

# 6) Plot
uv run python scripts/catalog/plot_julia_experiments.py --strategy julia-1
```

**Step-by-step guide:** [RUNBOOK.md](./RUNBOOK.md) (setup, eval, clean, pytest).

**Multi-engine / industry paper:** [OLAP_PAPER_RUNBOOK.md](./OLAP_PAPER_RUNBOOK.md) (warehouse benchmarks, cost–latency–accuracy); script conventions in [OLAP_BENCHMARKS.md](./OLAP_BENCHMARKS.md).

## Clean and re-run

```bash
# Preview
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --all
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --strategy julia-1
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --strategy julia-1 \\
  --run-id amazon_polarity_zero_shot_n200_seed42

# Delete (then re-run evaluate/compare scripts)
uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1
uv run python scripts/catalog/clean_experiment_runs.py --yes --all
```

`clean_experiment_runs.py` only removes **`data/benchmark_runs/`** (and legacy
`data/julia_evaluations/` if present). It does **not** delete datasets or Julia weights.

## `run.json` lifecycle

| Field | Meaning |
|-------|---------|
| `status` | `running` → `completed` (or patch to `failed` if you abort) |
| `started_at` / `finished_at` | ISO timestamps |
| `artifacts` | Relative filenames inside the run directory |

## Adding TypeSafe AI

Implemented: `scripts/eval/evaluate_typesafe.py`, `src/paretoscan/typesafe_filter.py`, strategy key **`typesafe-ai`**. Set **`TYPESAFE_API_KEY`** in `.env`. Same artifacts under `data/benchmark_runs/typesafe-ai/runs/<run_id>/`; `refresh_strategy_index("typesafe-ai")` runs at end of the eval script.

## Contrastive-LM (local clm-serve)

Implemented: `scripts/eval/evaluate_clm.py`, `src/paretoscan/clm_filter.py`, strategy key **`contrastive-lm`**. Requires **embed server + clm-serve** running (see `experiments/RUNBOOK.md`). One-time: `uv run --with contrastive-lm clm-download`. Eval: `uv run --with contrastive-lm python scripts/eval/evaluate_clm.py`.

## Proxy LR (embedding + logistic regression)

Implemented: `scripts/eval/evaluate_proxy_lr.py`, `src/paretoscan/proxy_lr_filter.py`, strategy **`proxy-lr`**. Train in **`paretoscan-train`**; eval into `data/benchmark_runs/proxy-lr/runs/` (`PROXY_LR_MODEL_DIR` or `--model-dir`).

## Strategy registry (model family)

Each benchmark **strategy** (folder under `data/benchmark_runs/`) is registered in **`src/paretoscan/strategy_registry.py`** with:

| Field | Example (julia-1) | Example (typesafe-ai) |
|-------|-------------------|------------------------|
| `model_family` | `decision_model` | `system_one` |
| `product` | Julia-1 | Jev |
| `vendor` | SupersonicLabs | TypeSafe AI |

Every run stores the same block as **`model_taxonomy`** in **`run.json`** and **`metrics.json`**. The catalog CSV adds `model_family`, `model_product`, `model_vendor`.

**Adding another System One or decision model:**

1. Add a `StrategyDefinition` row in `strategy_registry.py` (new `key` = folder name).
2. Add eval script + filter module; call `get_strategy(key)` when writing manifests/metrics.
3. Backfill older runs: `uv run python scripts/catalog/backfill_model_taxonomy.py`, then `list_experiment_runs.py --refresh-all`.

## Committed vs local

| Committed | Local only |
|-----------|------------|
| `experiments/README.md`, scripts, `src/paretoscan/experiment_runs.py` | Everything under `data/benchmark_runs/` |
| Small smoke `scripts/*.out.txt` (optional) | `reports/`, `logs/`, predictions |
