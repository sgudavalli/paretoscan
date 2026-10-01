# Three-repo architecture (scale)

Target layout for running many benchmarks without one monolith.

```
paretoscan-infra      Terraform → warehouses, datasets, IAM, table names
        │
        ▼  (qualified table ids, connection env vars)
paretoscan            benchmark scripts, benchmark_runs/, metrics catalog
        ▲
        │  (model bundles, endpoints, or local weight paths)
paretoscan-training   download HF weights, train proxies, export artifacts / serve
```

## Repo roles

| Repo | Owns | Does not own |
|------|------|----------------|
| **paretoscan-infra** | Terraform modules per engine (BQ, Snowflake, …), load jobs, secrets *names* in TF vars, outputs (table FQNs, connection hints) | Benchmark SQL, F1 metrics, Julia/Jev eval |
| **paretoscan-training** | `train_*`, embedding pipelines, HF cache, hyperparameter sweeps, export `manifest.json` + `classifier.joblib` (and optional inference endpoint for integration tests) | OLAP provisioning, final paper benchmark orchestration |
| **paretoscan** | `evaluate_*`, `benchmark_<engine>_*.py`, `experiment_runs.py`, `benchmark_workloads`, `data/benchmark_runs/` layout, strategy registry | Terraform, bulk training, warehouse create |

## Contracts (keep benchmarks comparable)

1. **Workload** — canonical prompts, labels, parquet schema: stay in **paretoscan** (`benchmark_workloads.py`, `proxy_benchmark` slugs). Infra loads data matching that schema; training uses the same parquet paths or slugs.
2. **Infra → paretoscan** — Terraform **outputs** e.g. `amazon_polarity_table_id`, `snowflake_database`; paretoscan scripts read env vars documented in both repos’ READMEs.
3. **Training → paretoscan** — versioned **export directory** or **URI** + manifest schema; paretoscan `evaluate_proxy_lr.py --model-dir` or future HTTP endpoint for “model reachable for test.”
4. **Run identity** — still `data/benchmark_runs/<strategy>/runs/<run_id>/` in **paretoscan** only; infra/training may emit run ids into env for traceability but not duplicate metrics stores.

## Scaling experiments

| You want | Where it runs |
|----------|----------------|
| Matrix: 5 strategies × 3 sample sizes | **paretoscan** scripts + `list_experiment_runs.py` / catalog |
| Matrix: 4 engines × same SQL workload | **paretoscan** `benchmark_*` per engine; tables from **infra** |
| Matrix: 10 embed models × LR | **paretoscan-training**; paretoscan only evals winners |
| Spin up / tear down dev warehouse | **paretoscan-infra** workspace per env (dev/staging) |

Orchestration at scale: Makefile / `just` / CI workflow in **paretoscan** that *calls* infra outputs and training artifacts by version tag — not copy-paste Terraform into benchmark PRs.

## Cursor / agents per repo

| Repo | Typical agent task |
|------|-------------------|
| paretoscan-infra | TF module, output table name, no Python benchmarks |
| paretoscan-training | train script, export bundle, smoke 10 rows |
| paretoscan | archetype A–F eval, `--samples 10`, PR with pytest mocks |

Paste the repo name in the task so agents do not add Terraform to paretoscan.

## Migration (current monolith)

1. Stand up **paretoscan-infra** with one engine + one dataset load; wire outputs to `.env`.
2. **paretoscan-train** (`../paretoscan-train`) owns `train_proxy_lr.py`; paretoscan is eval-only for proxy LR.
3. Handoff via `PROXY_LR_MODEL_DIR`, `--model-dir`, or `SYNC_TO_PARETOSCAN=1`.

## Risk to watch

- **Schema / workload drift** — fix with a tiny shared package later (`paretoscan-workloads` on PyPI or git dep) if copy-paste hurts; start with documented parquet columns only.
- **Too many repos for one person** — acceptable if boundaries are strict; merge training back only if it stays tiny.
