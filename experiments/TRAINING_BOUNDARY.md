# Model training vs benchmark repo (optional split)

**paretoscan** measures **accuracy / cost / latency** of semantic-filter **execution** (UDF, API, proxy inference in SQL-shaped workloads). **Fitting** models (proxy LR on embeddings, future tuners) can live elsewhere so this repo stays experiment scripts + `benchmark_runs/`, not training pipelines.

## Split (current)

| Piece | Location |
|-------|----------|
| Train proxy LR | **`paretoscan-train`** → `scripts/train_proxy_lr.py` → `data/exports/...` |
| Embed + classify at eval | **`paretoscan`** `proxy_embeddings.py`, `proxy_lr_filter.py` |
| Benchmark trained proxy | **`paretoscan`** `evaluate_proxy_lr.py` → `data/benchmark_runs/proxy-lr/` |
| Weights on disk | Train export dir, or `data/proxy_models/` after `SYNC_TO_PARETOSCAN=1` (git-ignored) |

## `paretoscan-training` (recommended at scale)

Use **`paretoscan-training`** when you want heavy or messy work off `main` here:

- Long `train-samples`, hyperparameter sweeps, many embedding models
- Notebooks, GPU jobs, experiment tracking (MLflow, etc.)
- Dependencies you do not want in paretoscan’s `uv.lock`

**Keep in paretoscan:**

- `evaluate_proxy_lr.py` (and `proxy_lr_filter.sem_filter` for SQLite demos)
- Strategy **`proxy-lr`** in `benchmark_runs/`
- Loading a **pre-built** bundle from disk via `--model-dir` / `set_model_dir()`

**Move to training repo:**

- `train_proxy_lr.py` (or successor trainers)
- Training configs, sweeps, large intermediate artifacts

## Contract (handoff between repos)

Training repo **produces** a directory paretoscan already understands:

```
manifest.json          # embed_model, class_names, dataset_slug, train_samples, …
classifier.joblib      # sklearn model
```

Copy or symlink into `data/proxy_models/<dataset_slug>/<embed_slug>/`, or set an absolute path:

```bash
uv run python scripts/eval/evaluate_proxy_lr.py \
  --model-dir /path/from/training-repo/export/amazon_polarity/all-MiniLM-L6-v2 \
  --samples 5000 --seed 42
```

Optional env for automation: `PROXY_LR_MODEL_DIR` (document in `.env.example` when you adopt the split).

Training repo should pin the **same** `benchmark_workloads` labels / parquet schema (import shared package, or duplicate the small manifest schema — avoid drift).

## Cursor agents

| Repo | Archetype | Agent work |
|------|-----------|------------|
| **Training** (external) | Train / embed / export | Full train smoke 10 rows; export bundle |
| **paretoscan** | **C** only if training stays here; else **A/B-style eval** | `evaluate_proxy_lr.py` + mocks; **no** new training stacks unless task says training stays in-repo |

In paretoscan tasks, say explicitly:

```text
Trained weights come from <training-repo>; do not add train_proxy_lr changes here.
Only wire evaluate_proxy_lr / --model-dir and RUNBOOK.
```

## Relation to infra split

| External repo | Owns |
|---------------|------|
| **`paretoscan-infra`** | Warehouses, tables, IAM, Terraform ([OLAP_BENCHMARKS.md](./OLAP_BENCHMARKS.md)) |
| **`paretoscan-training`** | HF weights, proxy LR / embed training, export bundles + optional model serving for tests |
| **`paretoscan`** | Benchmark scripts, `benchmark_runs/`, cross-strategy + cross-engine measurement |
