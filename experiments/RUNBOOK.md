# How to run experiments and tests

**Cloud OLAP (five engines):** [AGENTS.md](../AGENTS.md) Operations — not this runbook.  
**Local Julia / proxy / CLM evals:** below.

This repo has two different kinds of “tests”:

| Kind | Purpose | Command |
|------|---------|---------|
| **Unit tests** | Fast checks on `src/` logic (no models, no datasets) | `uv run pytest` |
| **Benchmark experiments** | Real inference on labeled data; results recorded under `data/benchmark_runs/` | Scripts in `scripts/` ([layout](../scripts/README.md)) |

Paper-oriented prose lives in **`abstract/`**. Numbers for the paper should come from **`data/benchmark_runs/catalog.json`** or **`reports/catalog.csv`**, not from memory.

For directory layout and run-id naming, see [README.md](./README.md).

For **paper-scale** multi-engine OLAP (sample sizes, cost), see [OLAP_PAPER_RUNBOOK.md](./OLAP_PAPER_RUNBOOK.md) after [AGENTS.md](../AGENTS.md) gate + smoke.

---

## One-time setup

From the repo root:

```bash
uv sync
```

### Julia-1 model weights (~551 MiB)

Inference reads a local checkpoint; nothing is downloaded at eval time.

```bash
uv run huggingface-cli download SupersonicLabs/Julia-1 \
  --revision a85b127321d580d65176c89ced8273f305745d85 \
  --local-dir data/Julia-1
```

Expect `data/Julia-1/config.json` to exist before running benchmarks.

### Benchmark datasets (inputs)

Proxy-benchmark tables (Amazon Polarity test parquet, etc.) live under `data/proxy_benchmark/`.

```bash
# One dataset
uv run python scripts/data/download_proxy_benchmark_datasets.py --only amazon_polarity

# Everything except gated mental health (default skip)
uv run python scripts/data/download_proxy_benchmark_datasets.py --all

# Gated SWMH (needs HF token + license accept on the Hub)
# Put HF_TOKEN in git-ignored .env at repo root, then:
uv run python scripts/data/download_proxy_benchmark_datasets.py --only mental_health
```

List available slugs:

```bash
uv run python scripts/data/download_proxy_benchmark_datasets.py --list
uv run python scripts/data/download_proxy_benchmark_datasets.py --list-tags
uv run python scripts/data/download_proxy_benchmark_datasets.py --list --tag proxy_approximation_paper
```

All slugs in the registry today are tagged **`proxy_approximation_paper`** (Chung et al. proxy-approximation / SIGMOD AI.IF Table 3 suite). Tags are stored in each download’s `manifest.json` for provenance when you add other suites later.

---

## Cursor Cloud Agents

One-time: connect the repo on [cursor.com/agents](https://cursor.com/agents), build from `.cursor/environment.json`, add secrets from `.env.example` in the dashboard.

For each task, use the prompt block in [CURSOR_TASK_TEMPLATE.md](./CURSOR_TASK_TEMPLATE.md). Prefer **library** tasks for unattended runs (pytest only). **Experiment** tasks need datasets under `data/` or explicit download steps in the prompt.

CI on pull requests: `.github/workflows/ci.yml` (ruff + pytest).

### Agent smoke (10 rows — not full benchmarks)

Constants: `src/paretoscan/smoke_defaults.py` (`AGENT_EVAL_SAMPLES = 10`).

| Goal | Example |
|------|---------|
| Julia eval smoke | `uv run python scripts/eval/evaluate_julia.py --samples 10 --seed 42` |
| Proxy LR train + eval | `paretoscan-train`: `train_proxy_lr.py --train-samples 10`; then `evaluate_proxy_lr.py --samples 10` |
| Compare strategies | `compare_julia.py --samples 10 --seed 42` |

Agents must **not** use `--samples 0` or omit `--samples` (defaults to 5000 on most eval scripts). Humans run larger `samples` from the sections below when recording paper numbers.

## Smoke checks (optional)

Confirm Julia loads and classifies text:

```bash
uv run python scripts/demos/julia_hello_world.py
```

Tiny SQL UDF demo (in-memory SQLite):

```bash
uv run python scripts/demos/julia_reviews_sql.py
```

---

## Julia-1 accuracy experiments (Amazon Polarity)

Default data source: **`data/proxy_benchmark/amazon_polarity/data.parquet`** (400K test rows).

Each completed run creates:

```
data/benchmark_runs/julia-1/runs/<run_id>/
  run.json
  metrics.json
  predictions.csv   # unless --no-predictions
```

### Standard runs

```bash
# Quick estimate (200 reviews, seed 42)
uv run python scripts/eval/evaluate_julia.py --samples 200 --seed 42

# Larger sample (default in script is 5000)
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42

# Full test split (400K inferences — hours on CPU; skip huge CSV)
uv run python scripts/eval/evaluate_julia.py --samples 0 --seed 42 --no-predictions
```

The script prints accuracy, macro F1, confusion matrix, and the run directory path.

### Re-runs and variants

Same `samples` + `seed` → same **run id**; the script refuses to overwrite unless you ask:

```bash
# New id suffix
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42 --tag v2

# Replace existing directory
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42 --overwrite
```

Optional SQLite test rows instead of parquet (if you built a DB elsewhere):

```bash
uv run python scripts/eval/evaluate_julia.py --db /path/to/amazon_polarity.sqlite --samples 200
```

---

## Zero-shot vs few-shot comparison

Compares two approaches on the **same** test rows; few-shot examples come from the HF **train** split.

```bash
uv run python scripts/eval/compare_julia.py --samples 200 --seed 42
```

Output uses the same `data/benchmark_runs/julia-1/runs/<run_id>/` tree plus `comparison.csv`.

---

## Inspect and export results

Refresh indexes after adding or deleting runs:

```bash
uv run python scripts/catalog/list_experiment_runs.py --refresh-all
```

Print catalog:

```bash
uv run python scripts/catalog/list_experiment_runs.py
uv run python scripts/catalog/list_experiment_runs.py --strategy julia-1
uv run python scripts/catalog/list_experiment_runs.py --json
```

Spreadsheet export:

```bash
uv run python scripts/catalog/list_experiment_runs.py --export-csv default
# → data/benchmark_runs/reports/catalog.csv
```

Plot accuracy / macro F1 for one strategy or the whole catalog:

```bash
uv run python scripts/catalog/plot_julia_experiments.py --strategy julia-1
# PNG under data/benchmark_runs/reports/
```

Side-by-side Julia vs TypeSafe on the **same** run ids (matched sample size and seed):

```bash
uv run python scripts/catalog/plot_strategy_compare.py
# → data/benchmark_runs/reports/compare_julia-1_vs_typesafe-ai_<timestamp>.png
```

---

## Clean results and re-run

Removes **only** experiment artifacts under `data/benchmark_runs/` (not datasets, not `data/Julia-1/`).

```bash
# Preview
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --all
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --strategy julia-1
uv run python scripts/catalog/clean_experiment_runs.py --dry-run --strategy julia-1 \
  --run-id amazon_polarity_zero_shot_n200_seed42

# Delete
uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1
uv run python scripts/catalog/clean_experiment_runs.py --yes --all
uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1 \
  --run-id amazon_polarity_zero_shot_n5000_seed42
```

Typical reset + re-benchmark:

```bash
uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1
uv run python scripts/eval/evaluate_julia.py --samples 200 --seed 42
uv run python scripts/eval/evaluate_julia.py --samples 5000 --seed 42
uv run python scripts/catalog/list_experiment_runs.py --refresh-all
```

---

## Unit tests (pytest)

No network, no Julia weights, no parquet — validates parsing, SQL wiring, and helpers.

```bash
uv run pytest
uv run pytest tests/test_julia_filter.py -q
uv run ruff check .
```

---

## Long jobs

For multi-hour runs (e.g. `--samples 0`), use `tmux` or `nohup` and tee logs into `data/benchmark_runs/logs/` if you want a console transcript. The authoritative record remains **`metrics.json`** and **`run.json`** in the run directory.

---

## What to cite in the paper

For each claim, note:

- **Strategy** (e.g. `julia-1`)
- **run_id** (e.g. `amazon_polarity_zero_shot_n5000_seed42`)
- **Prompt** from that run’s `run.json` (`prompt.instructions`, `prompt.criteria`)
- **Metrics** from `metrics.json` (accuracy, per-class F1, timing)

Cross-strategy work (TypeSafe AI, proxies, cloud engines) should add new folders under `data/benchmark_runs/<strategy>/runs/` using the same artifact pattern so `catalog.json` stays unified.

---

## TypeSafe AI (Jev API)

Uses the [official Python SDK](https://docs.typesafe.ai/introduction/quickstart#code-it-the-python-sdk) (`typesafe-sdk`). Set **`TYPESAFE_API_KEY`** in repo-root `.env` (see `.env.example`). Optional: **`TYPESAFE_DEFAULT_MODEL`** (default `jev-latest`).

Each API call is one row (naive UDF baseline). Results land under `data/benchmark_runs/typesafe-ai/runs/<run_id>/`.

```bash
uv run python scripts/eval/evaluate_typesafe.py --samples 200 --seed 42
uv run python scripts/eval/evaluate_typesafe.py --samples 5000 --seed 42
```

`metrics.json` includes `typesafe_usage` (token counts and request count) for cost comparisons with Julia-1.

### Cost fields (API + imputed compute)

Both eval scripts write a **`cost`** block in `metrics.json` and `run.json`:

| Field | Meaning |
|-------|---------|
| `api_cost_usd` | **Julia:** always `0`. **Jev:** `input_tokens × TYPESAFE_INPUT_USD_PER_MTOK / 1e6` (default rate **0.042** / M input tokens; verify on [TypeSafe models](https://docs.typesafe.ai/models)). |
| `compute_cost_usd` | Local eval wall time × **`COMPUTE_USD_PER_HOUR` / 3600** (default **$0.05/h** — set in `.env` to match your machine or a cloud reference). |
| `total_cost_usd` | `api_cost_usd + compute_cost_usd` |
| `*_per_row` | Same values divided by `sample_size` |

Override rates in `.env`: `TYPESAFE_INPUT_USD_PER_MTOK`, `COMPUTE_USD_PER_HOUR` (see `.env.example`).

Refresh the catalog so CSV and compare plots pick up cost (older runs without a `cost` block are **derived** from tokens + seconds on refresh):

```bash
uv run python scripts/catalog/list_experiment_runs.py --refresh-all --export-csv default
uv run python scripts/catalog/plot_strategy_compare.py
```

The compare chart is 2×2: accuracy, macro F1, **API cost**, **total cost** (grouped bars per strategy).

---

## Contrastive-LM (local Option 2)

Local **System One** heads (`CLM_v0.1-8B`) via **`clm-serve`**, with **4096-d** embeddings from **Qwen3-8B** (not LM Studio chat / not 768-d embedders).

**One-time:** `uv run --with contrastive-lm clm-download` (weights under `~/.cache/clm/`).

**Terminal A — encoder:**

```bash
uv run --with transformers python scripts/demos/clm_local_embed_server.py --port 8094
```

**Terminal B — CLM API** (keep running during eval):

```bash
export CLM_EMB_URL=http://127.0.0.1:8094/v1/embeddings
export CLM_EMB_MODEL=qwen3-8b
uv run --with contrastive-lm clm-serve --port 8700 \
  --emb-url "$CLM_EMB_URL" --emb-model qwen3-8b --no-ui
```

**Terminal C — benchmark** (same prompt/criteria as Julia and TypeSafe):

```bash
uv run --with contrastive-lm python scripts/eval/evaluate_clm.py --samples 5000 --seed 42
```

Artifacts: `data/benchmark_runs/contrastive-lm/runs/<run_id>/`. `run.json` records `clm_base_url`, `clm_emb_url`, and `clm_emb_model` when set. `metrics.json` includes **`clm_usage`** (billing units / requests). API cost is typically **0**; **`cost.compute_cost_usd`** still uses wall time × `COMPUTE_USD_PER_HOUR`.

Smoke: `uv run --with contrastive-lm python scripts/demos/clm_hello_world.py` (starts a short-lived `clm-serve` for the CLM step).

Three-way compare (after matched runs exist):

```bash
uv run python scripts/catalog/report_strategy_compare.py --strategies julia-1 typesafe-ai contrastive-lm
uv run python scripts/catalog/plot_strategy_compare.py --strategies julia-1 typesafe-ai contrastive-lm
```

Writes `data/benchmark_runs/reports/compare_<strategies>_<run_id>.md` and `.png`.

---

## Proxy LR (embedding + logistic regression)

Cheap **proxy approximation**: pick a [sentence-transformers](https://www.sbert.net/) model, train **sklearn LogisticRegression** on embeddings, expose **`sem_filter`** for SQL/Python (same good/bad prompt as other strategies).

**Train** in sibling repo **`paretoscan-train`** (see its README):

```bash
cd ../paretoscan-train
SYNC_TO_PARETOSCAN=1 uv run python scripts/train_proxy_lr.py \
  --embed-model sentence-transformers/all-MiniLM-L6-v2 \
  --train-samples 10000 --train-seed 123 --overwrite
```

Export: `paretoscan-train/data/exports/<dataset>/<embed_slug>/` or sync to `data/proxy_models/...`.

**Eval** (in **paretoscan**):

```bash
export PROXY_LR_MODEL_DIR=../paretoscan-train/data/exports/amazon_polarity/sentence-transformers__all-MiniLM-L6-v2
uv run python scripts/eval/evaluate_proxy_lr.py --samples 5000 --seed 42
```

Or `--model-dir <export path>`. Inference is **in-process** (load joblib + embed with sentence-transformers), not HTTP.

Other embed models: any `sentence-transformers/*` id (e.g. `BAAI/bge-small-en-v1.5`); train and eval with matching `--embed-model` / `--model-dir`.

Records land under `data/benchmark_runs/proxy-lr/runs/<run_id>/`.

---

## LM Studio (Qwen chat, per-row LLM)

Naive **chat/completions** baseline via [LM Studio](https://lmstudio.ai/) OpenAI-compatible API.

Set in `.env`:

```bash
LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
LM_STUDIO_MODEL=qwen/qwen3-8b
LM_STUDIO_MAX_TOKENS=8
LM_STUDIO_DISABLE_THINKING=1
LM_STUDIO_REASONING_EFFORT=none
```

Use the **model id** from `GET /v1/models` for a **loaded** chat model (e.g. **`qwen/qwen3-8b`**
for Qwen3 8B 4-bit in LM Studio). Short ids like `qwen3-8b` often fail with *“Failed to resolve
model metadata”* even when listed—use the full id LM Studio shows for the loaded GGUF/MLX variant.

**LM Studio checklist (8B 4-bit):** load **Qwen3 8B** (Q4_K_M or similar), start server, set
Inference **Reasoning effort → none**, use `LM_STUDIO_MODEL=qwen/qwen3-8b`.

**Speed:** Qwen3 defaults to *thinking* (hundreds of hidden tokens per row). With
`LM_STUDIO_DISABLE_THINKING=1` the client sends `reasoning_effort: none` so the model answers
in ~2 output tokens (~**0.1–0.5 s/row** on warm **8B 4-bit** vs ~0.5 s on 27B). Still 5000 sequential HTTP
calls — use `--samples 200` for pilots or a smaller loaded model (8B) when chat works.

```bash
uv run python scripts/eval/evaluate_lm_studio.py --samples 5000 --seed 42
```

Artifacts: `data/benchmark_runs/lm-studio-qwen/runs/<run_id>/`.
