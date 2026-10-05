# OLAP industry paper runbook (apples-to-apples)

Human checklist for **multi-engine** ParetoScan experiments aimed at an **industry / experiments-track** paper: same workload, same labels, same sampling—then report **accuracy, latency, and cost** when **semantic SQL** uses language models (or controlled baselines) inside each warehouse.

**Related:** engine script conventions [OLAP_BENCHMARKS.md](./OLAP_BENCHMARKS.md); local strategy evals [RUNBOOK.md](./RUNBOOK.md); run artifacts [README.md](./README.md). Provisioning tables and cloud accounts lives in **`paretoscan-infra`** (not this repo).

**Workload spec id for paper v1:** `paretoscan-olap-v1` (cite this in every `run.json` once OLAP benchmark scripts exist).

---

## 0. Apples-to-apples charter (lock before any engine work)

| Knob | Fixed choice (v1) |
|------|-------------------|
| **Input data** | `data/proxy_benchmark/` only — labeled **source** tables, not `proxy_models/` or `benchmark_runs/`. |
| **Primary dataset** | `amazon_polarity` — columns `label`, `title`, `content`; ~400k test rows in `data.parquet`. |
| **Secondary dataset** | `banking77` — columns `label`, `text`; use `labels.json` for intent names. |
| **Ground truth** | Column `label`; class names and prompts from `src/paretoscan/benchmark_workloads.py`. |
| **Row identity** | Column **`row_id`** in parquet and every warehouse table (`0 … N−1`, `paretoscan-olap-v1`). |
| **Read sampling** | **`seed` + `sample_size`** → sorted `row_id` list (`eval_row_ids` / `olap_reads.seeded_row_ids`). Sub-batches: positions in that list (e.g. rows 1–10 of 100) via `slice_sample_positions`. SQL: **`WHERE row_id IN (...)`** — no `ORDER BY` required. |
| **Sample sizes** | **Pilot:** `n=500`, `seed=42`. **Paper main:** `n=5000`, `seed=42`. Larger `n` or full split only after pilots; **same row ids on all engines**. |
| **Semantic task** | Same **instructions** and **criteria** as the Julia workload (e.g. Amazon: *“Is the customer review good or bad?”*; `good` / `bad`). LLM strategies use the **same prompt template** wherever you control it. |
| **SQL shape (v1)** | One canonical query per dataset: `SELECT … FROM <table> WHERE <semantic_predicate>(<text columns>)` with **no extra predicates** (partition-pruned variants = v2). |
| **Quality metrics** | Accuracy, precision, recall, F1 vs `label` (same as local `evaluate_*.py`). |
| **Latency** | Wall-clock per benchmark job; report **mean and p95** over **R=5** repeated runs on a **warm** warehouse (define R in `run.json`). |
| **Cost** | **Dollars or vendor credits** per query (or per 1k rows)—bytes scanned, warehouse credits, RPU, LLM tokens. Do not report cloud LLM paths with latency alone. |
| **Artifacts** | Same shape as local runs: `run.json`, `metrics.json`, optional `predictions.csv` (columns: `row_id`, `label`, `prediction`). |

**Fairness:** If engine E cannot run strategy S (no vendor AI SQL, UDF limits, etc.), record **N/A** and a one-line reason. Main Pareto plots use the **intersection** of (engine × strategy) cells; include a **capability matrix** for the full grid.

**Agents:** smoke runs use **at most 10 rows** (`src/paretoscan/smoke_defaults.py`). Paper numbers are **human-scheduled** with explicit `--samples` / `n`.

---

## 1. Managed services and data (no self-hosted clusters)

Use **vendor serverless** offerings only; one **logical** copy of benchmark parquets per cloud, identical schema, registered for SQL.

### 1.1 GCP — BigQuery

- [ ] Project with billing; optional billing export / labels for the benchmark project.
- [ ] Dataset (e.g. `paretoscan_proxy`) and tables `amazon_polarity`, `banking77` matching parquet columns.
- [ ] Load once from GCS (upload `data/proxy_benchmark/<slug>/data.parquet`); record load job id and `COUNT(*)` vs local `manifest.json`.
- [ ] Enable paths needed for **LLM / remote inference** (BigQuery AI, remote functions, Cloud Run backend—document SKUs and preview status).
- [ ] Credentials in `.env` (document names in `.env.example`); never commit secrets.

### 1.2 AWS — Redshift Serverless, Snowflake, ClickHouse Cloud (and optional Databricks)

- [ ] **One S3 bucket** (e.g. `paretoscan-benchmark-<account>`) with prefix `proxy_benchmark/<slug>/data.parquet`.
- [ ] **Redshift Serverless:** namespace + workgroup; native table or external table from S3; **fixed** capacity settings for all timed runs.
- [ ] **Snowflake:** database/schema (e.g. `PARETOSCAN.PROXY_BENCHMARK`); stage + `COPY INTO` or external table; **fixed warehouse size** for all Snowflake timings.
- [ ] **ClickHouse Cloud:** table from S3 or parquet ingest; **fixed** service tier for all runs.
- [ ] **Databricks (optional):** Unity Catalog table on the **same** S3 prefix—avoid a second physical copy where possible.
- [ ] Storage integrations / IAM; note **egress** and who pays for cross-service reads.
- [ ] Optional: Cost Explorer tags or CUR for benchmark resources.

### 1.3 Azure — Microsoft Fabric Warehouse (when added)

- [ ] Fabric workspace + **Warehouse** capacity (serverless/SKU **fixed** for the paper window).
- [ ] **OneLake / ADLS:** same parquet layout; table names and schemas mirror GCP/AWS.
- [ ] **SQL over open formats in OneLake** (Delta shortcuts): treat as a **separate engine row** in the matrix, not the same cell as Fabric Warehouse-only SQL.

### 1.4 Post-load validation (every engine)

- [ ] `COUNT(*)` matches local `manifest.json` per slug.
- [ ] Spot-check rows `0`, `1`, `42`, `499` (hash or eyeball) **identical** across engines.
- [ ] Single sheet of fully qualified table names (for `.env` and the paper appendix).

### 1.5 LLM and API accounts (semantic strategies)

- [ ] **Upper-bound LLM:** one pinned **model id**, **max tokens**, and API (OpenRouter, Azure OpenAI, Bedrock, etc.) for remote UDF / external function paths.
- [ ] **Small-model baseline:** e.g. Julia-1 via the **same per-row invocation contract** as LLM UDFs where possible (fair “in-SQL inference” story).
- [ ] **Proxy anchor (non-LLM):** `proxy-lr` on parquet locally or lightweight scorer in-warehouse—optional Pareto **cheap** point; label clearly if not comparable to LLM cells.

---

## 2. Execution strategies (matrix rows)

Same **logical predicate** per cell where the engine allows it:

| Id | Strategy | Paper role | Uses LLM? |
|----|----------|------------|-----------|
| **S0** | Scan / `SELECT` without semantic function | Warehouse overhead baseline | No |
| **S1** | Naive semantic UDF / remote call **per row** evaluated | Core “give up” curve vs cost | Yes (or small LM) |
| **S2** | Vendor **native AI SQL** (Cortex, BQ AI, etc.) | Product path vs custom UDF | Yes |
| **S3** | Proxy / cascade (cheap filter → LLM on survivors) | v2 if v1 budget is tight | Partial |
| **S4** | Local reference (`evaluate_julia.py`, `evaluate_typesafe.py` on parquet) | Not a warehouse; anchors quality wiring | Varies |

**Paper narrative:** S1 vs S2 = custom vs vendor semantic SQL; S1 vs S4 = warehouse tax; plot **F1 vs $** and **F1 vs p95 latency** per engine.

---

## 3. Implementation tasks (this repo)

OLAP `scripts/olap/benchmark_<engine>_*.py` are **planned** ([OLAP_BENCHMARKS.md](./OLAP_BENCHMARKS.md)). Before main runs:

- [ ] **3.1** Workload manifest (YAML/JSON under `experiments/` or `data/`) listing datasets, `n`, `seed`, SQL templates, strategies—single source of truth for `paretoscan-olap-v1`.
- [ ] **3.2** Shared result schema: timing fields, cost fields, `workload_spec_id`, engine, strategy, table FQN, model ids.
- [ ] **3.3** One script per engine family; module docstring: env vars, example command, artifact path; CI smoke **10 rows** or mocked client.
- [ ] **3.4** Per-engine UDF / remote function deployment checklist (track outside git if needed).
- [ ] **3.5** Predictions file for sampled `row_id`s so F1 can be recomputed across engines.

**Artifact home (pick when first engine lands):** `data/benchmark_runs/olap/<engine>/runs/<run_id>/` and refresh a strategy-level `index.json`; merge into `catalog.json` via `list_experiment_runs.py --refresh-all`.

---

## 4. Experiment phases

### GCP (BigQuery) — commands

**Warehouse reload (after local parquets + `metadata.json`):** in sibling repo **paretoscan-infra**, follow `OLAP_WAREHOUSE_RELOAD.md` (`scripts/sync_proxy_benchmark_to_s3.sh` → GCS mirror → load SQL → smoke tests).

One-time: `uv sync --group olap`, configure per-engine auth in `paretoscan/.env` ([scripts/olap/README.md](../scripts/olap/README.md) — BigQuery ADC, Snowflake PAT + network policy, etc.). Gate each engine: `--setup-check` on `amazon_polarity`.

```bash
# Gate before timed runs
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --setup-check

# S4 local reference (same charter sample)
uv run python scripts/eval/evaluate_julia.py --parquet data/proxy_benchmark/amazon_polarity/data.parquet --samples 500 --seed 42

# BQ S0 read baseline
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --strategy s0 --samples 500 --seed 42

# BQ fetch + Julia (amazon_polarity only; banking77 has >20 classes for Julia)
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --strategy pull-julia --samples 500 --seed 42

# banking77: S0 only until LLM / vendor SQL strategy exists
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset banking77 --strategy s0 --samples 500 --seed 42
```

Artifacts: `data/benchmark_runs/olap-bigquery/runs/<run_id>/`.

### Phase A — Validation

- [ ] Local reference: `uv run python scripts/eval/evaluate_julia.py --samples 500 --seed 42` on `amazon_polarity`.
- [ ] Per engine: **10 rows**, seed 42 — wiring and UDF smoke.
- [ ] Per engine: **500 rows**, seed 42 — first cost / latency / F1 cell.

### Phase B — Main paper (Amazon polarity)

For each **engine × strategy** in the intersection:

- [ ] `n=5000`, `seed=42` (reuse the same exported row-id list everywhere).
- [ ] **R=5** warm repeats; record mean and p95 wall-clock.
- [ ] Capture vendor billing (BQ bytes, Snowflake credits, Redshift RPU, ClickHouse units, LLM tokens).
- [ ] Run id pattern: `amazon_polarity_<strategy>_n5000_seed42_<engine>` (align with [README.md](./README.md) where possible).

### Phase C — Secondary (banking77)

- [ ] Same protocol: `n=500` then `n=5000`, seed 42.
- [ ] Note 77-way labels: Julia-style strategies cap at 20 classes—document which strategies apply ([benchmark_workloads.py](../src/paretoscan/benchmark_workloads.py)).

### Phase D — Optional (v2)

- [ ] Selectivity: cheap SQL filter then semantic predicate on survivors.
- [ ] Lake SQL on open formats (Athena, Fabric OneLake, Trino): **separate matrix row**; same parquet bytes and labels.
- [ ] Scale run (50k or full 400k) on **one** cheap strategy only.

---

## 5. Analysis and paper outputs

- [ ] **Capability matrix** (engines × strategies): supported / preview / N/A.
- [ ] **Pareto figures:** cost (or $/1k rows) vs F1; p95 latency vs F1; one point per engine+strategy.
- [ ] **Table 1:** workload spec `paretoscan-olap-v1`, datasets, sample sizes, regions, serverless SKU names (dated).
- [ ] **Table 2:** Amazon polarity main results (`n=5000`).
- [ ] **Table 3:** Banking77 or cross-engine summary.
- [ ] `uv run python scripts/catalog/list_experiment_runs.py --export-csv` → appendix `catalog.csv`.
- [ ] **Limitations:** pinned model versions, no custom VPC, strategies not available on all engines, serverless autoscale variance.

---

## 6. Engine notes (serverless)

| Engine | Watch for |
|--------|-----------|
| **BigQuery** | Bytes billed; remote function cold start; AI pricing separate from scan. |
| **Redshift Serverless** | RPU scaling; per-row UDF throughput limits. |
| **Snowflake** | Fixed warehouse size; Cortex token billing; auto-suspend during timed runs. |
| **ClickHouse Cloud** | UDF / executable model differs from cloud warehouses; fixed tier. |
| **Fabric Warehouse** | T-SQL and AI surface vs **OneLake** open-format SQL—do not merge into one cell. |

---

## 7. Scope guard (v1)

- No self-hosted ClickHouse, Trino, or Kubernetes in v1 unless explicitly added as a new engine row.
- No new datasets without updating `benchmark_workloads.py` and this charter.
- No per-engine prompt tuning.
- Claims are **measured tradeoffs** for defined predicates—not “the warehouse understands language.”

---

## Minimum publishable slice (if time is tight)

1. **One dataset:** `amazon_polarity`, **n=5000**, **seed=42**.
2. **Engines:** BigQuery, Snowflake, Redshift Serverless, ClickHouse Cloud (+ Fabric when ready).
3. **Strategies:** S0, S1, S2 (where available).
4. **Three numbers per cell:** F1, p95 latency, $ (or normalized cost per 1k rows).

That supports an industry narrative: **same semantic SQL intent, same labels, different engines—accuracy–cost–latency frontiers.**
