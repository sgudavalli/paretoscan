# Cursor / Cloud Agent task template

ParetoScan is a **lab**: many one-off experiments, not one app. Pick an **archetype** below, then paste the generic block (or archetype add-on).

---

## Experiment archetypes (where work happens)

| Archetype | Your goal | Usually starts from | Artifacts | Agent proves “working” with |
|-----------|-----------|---------------------|-----------|------------------------------|
| **A. API eval (Jev / TypeSafe)** | Script + run N labeled rows via API | `evaluate_typesafe.py`, `download_proxy_benchmark_datasets.py` | `data/benchmark_runs/typesafe-ai/...` | **10 rows** + `TYPESAFE_API_KEY`; you run **1000** locally |
| **B. Local open weights (HF)** | Download weights + eval script | `evaluate_julia.py`, `julia_filter.py`, `data/Julia-1/` | `data/benchmark_runs/julia-1/...` | **10 rows** if weights exist; full download often **you** or local agent |
| **C. Proxy LR** | Train **or** eval trained proxy | Training may be **external repo** ([TRAINING_BOUNDARY.md](./TRAINING_BOUNDARY.md)); here: `evaluate_proxy_lr.py`, `--model-dir` | `data/proxy_models/...` + `benchmark_runs/proxy-lr/...` | In-repo train smoke **10/10** only if training stays here; else eval-only |
| **D. Other local stack (CLM, LM Studio, OpenRouter)** | Wire model + `evaluate_*.py` pattern | Matching `evaluate_*.py` + filter in `src/` | `data/benchmark_runs/<strategy>/...` | **10 rows**; LM Studio = **local Mac only** |
| **F. OLAP engine** (BQ, Databricks, Redshift, Snowflake, …) | Load table + SQL semantic predicate + benchmark | `experiments/OLAP_BENCHMARKS.md`; `scripts/olap/benchmark_<engine>_*.py` | `data/benchmark_runs/` (convention TBD per first engine) | Agent: **scaffold + smoke LIMIT 10**; full load/query = **you**, local creds |

**Rule of thumb:** Agent task = **create or extend script + integration smoke (10 rows)**. **Research run (1000+, full download, BQ bill)** = you (or explicit prompt with sample size + “I accept cost”).

**Where it runs:**

| Need | Prefer |
|------|--------|
| Jev / OpenRouter / TypeSafe API | **Cloud** (secrets in dashboard) or local |
| HF weights, LM Studio, large parquet | **Local** (This Mac / `agent -w`) |
| Proxy train @ 10k rows | **Local** or GPU box |
| OLAP warehouses (BQ, Snowflake, Databricks, Redshift) | **Local** + vendor credentials (never commit); agents scaffold only |

---

## Paste this (all tasks)

```
You are working in the ParetoScan research repo (semantic filters in OLAP — accuracy vs cost/latency).

Read first: AGENTS.md, CODING_STANDARDS.md, experiments/RUNBOOK.md.

Archetype: [A | B | C | D | F | library | docs]  (see table above; F = OLAP — experiments/OLAP_BENCHMARKS.md)
Task type: [library | experiment | docs]
Task: [one sentence — what you want]
Human run later (optional): [e.g. 1000 samples with Jev — agent only smoke 10]

Models and API keys (when the task uses an LLM or external API):
- Read model ids from environment variables; document new vars in .env.example.
- Do not hardcode model names in scripts when an env var exists for that integration.
- Local: .env (git-ignored). Cloud Agents: same names in the paretoscan environment Secrets tab.
- OpenRouter: OPENROUTER_API_KEY + OPENROUTER_MODEL
- TypeSafe: TYPESAFE_API_KEY + TYPESAFE_DEFAULT_MODEL (see typesafe_filter.py)
- LM Studio: LM_STUDIO_BASE_URL + LM_STUDIO_MODEL
- CLM: CLM_DEFAULT_MODEL, CLM_EMB_MODEL (see RUNBOOK)

Smoke / verification (mandatory unless I give explicit larger numbers):
- At most 10 rows for any train, eval, embed, or inference loop (see paretoscan.smoke_defaults).
- evaluate_* scripts: always --samples 10 --seed 42 (never default 5000; never --samples 0).
- train_proxy_lr.py: --train-samples 10 --eval-samples 10 --train-seed 123 --eval-seed 42.
- compare_* / multi-strategy: same 10-row eval slice and seed 42.
- Prefer uv run python -m pytest for library changes; only run scripts when the task is experiment-shaped.
- Do not download full datasets unless the task requires it; if you must, --only one small slug (e.g. amazon_polarity) and still eval with --samples 10.

If library:
- Change src/paretoscan/ and tests/; keep scripts thin.
- Before finishing: uv run ruff check . && uv run ruff format --check . && uv run python -m pytest -q
- No Julia/CLM/API eval scripts unless I asked.

If experiment:
- Add or extend scripts/ (snake_case name; Kanban task-id prefix only if I gave one).
- Reuse evaluate_*.py / experiment_runs.py; artifacts under data/benchmark_runs/ (git-ignored).
- When you must prove the script runs, use the smoke flags above only.
- Optional: commit scripts/<name>.out.txt smoke only if I asked.
- Do not commit data/, weights, or secrets. Use .env.example for new env vars.

Git (when I want a PR):
- Branch from main: cursor/<short-slug> or wt/<topic>
- One focused commit; message explains why.
- Push and open PR with gh; include Test plan (pytest + any script you ran).
- Do not merge. Do not force-push main.

Out of scope unless I say so: new ML architectures, unrelated refactors, committing large artifacts.
```

---

## Cloud Agents checklist (one-time)

1. Connect this GitHub repo in the [Cloud Agents dashboard](https://cursor.com/agents).
2. Let Cursor build the environment from `.cursor/environment.json` (`uv sync`), or run guided setup once.
3. Add secrets in the dashboard (not in git): mirror `.env.example` (e.g. `HF_TOKEN`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `TYPESAFE_API_KEY`).
4. Start tasks with **Cloud** selected; enable **open PR when done** if you want review without local push.
5. Heavy evals still need datasets under `data/` on the agent machine — prompt `download_proxy_benchmark_datasets.py --only …` or run benchmarks locally.

---

## Archetype add-ons (paste under the main block)

### A — Jev / TypeSafe + dataset + eval script

```
Archetype A. Dataset: [amazon_polarity | other slug from proxy_benchmark registry].
Deliverable: script or extend evaluate_typesafe.py; record runs under data/benchmark_runs/typesafe-ai/.
Secrets: TYPESAFE_API_KEY, optional TYPESAFE_DEFAULT_MODEL (default jev-latest).
Agent verify: download --only <slug> if missing, then evaluate_typesafe.py --samples 10 --seed 42.
Do not run 1000 unless I explicitly set sample size in this message.
```

### B — Hugging Face open weights + eval

```
Archetype B. Model: [e.g. Julia-1 in data/Julia-1 or other HF repo id].
Deliverable: download path documented in script docstring; eval via evaluate_julia.py or new evaluate_<name>.py using experiment_runs layout.
Agent verify: --samples 10 --seed 42 only. Weight download may require HF_TOKEN for gated models.
```

### C — Proxy LR (train in-repo OR eval-only)

See TRAINING_BOUNDARY.md. If training is external, do **not** change train_proxy_lr here — only evaluate + `--model-dir`.

```
Archetype C. Mode: [train-here | eval-only].
Parquet: data/proxy_benchmark/<slug>/data.parquet (eval). Model dir: [--model-dir path | train then default data/proxy_models/...].
train-here: train_proxy_lr.py smoke --train-samples 10 --eval-samples 10, then evaluate_proxy_lr.py --samples 10 --seed 42.
eval-only: evaluate_proxy_lr.py --model-dir <exported bundle> --samples 10 --seed 42; document path in PR.
```

### D — Local / API hello (OpenRouter, CLM, LM Studio)

```
Archetype D. Stack: [openrouter | clm | lm_studio]. Use env vars from .env.example; LM Studio only on local Mac.
Agent verify: one call or --samples 10; follow RUNBOOK for that strategy.
```

### F — OLAP engine (BigQuery, Databricks, Redshift, Snowflake, …)

Read experiments/OLAP_BENCHMARKS.md first. **No infra in this repo** (no Terraform, no create-dataset, no bulk load) — tables and IAM are provisioned elsewhere; scripts assume they exist.

```
Archetype F. Engine: [bigquery | databricks | redshift | snowflake | clickhouse].
Existing table (required): [fully qualified table id — must already exist via external infra].
Semantic SQL: [describe predicate — align with benchmark_workloads.py intent where possible].
Deliverable: scripts/olap/benchmark_<engine>_<short_topic>.py — connect, run benchmark SQL on that table, record timing + row counts; docstring links to external infra setup (URL or repo name I provide).
Agent verify: mocked driver in pytest OR LIMIT 10 only. No IaC, no load pipelines, no new cloud resources in paretoscan.
Human run later: [e.g. 1000 rows, capture billing] after infra repo has loaded data.
```
