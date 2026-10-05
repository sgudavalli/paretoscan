# Agent context — paretoscan

Read this file first in a new session to understand **why this repo exists** and what “done” means for research work here. For **how** to implement (uv, scripts, tests, PRs), follow [CODING_STANDARDS.md](./CODING_STANDARDS.md).

## What this repo is for

**ParetoScan** is a research project on **semantic queries inside database systems**: natural-language predicates in SQL (semantic filters, ranking, classification over text columns). The scientific question is not “which model wins a leaderboard,” but **what you give up** when you choose a cheaper or faster execution path—**accuracy and recall traded against cost, latency, and operational complexity**—and whether those tradeoffs are **comparable across engines and strategies** on the same workload.

**Primary activity here:** **run controlled experiments and record results.** Scripts under `scripts/` execute benchmarks; artifacts land under git-ignored `data/benchmark_runs/` (`run.json`, `metrics.json`, optional `predictions.csv`, strategy-level `index.json`, repo-wide `catalog.json`). See [experiments/README.md](./experiments/README.md). Prose for the paper—abstract, positioning, venue notes—lives under **`abstract/`**; agents should help refine that text, not treat it as executable research code.

**Do not confuse:** `data/` = datasets, model weights, and **measured runs**; `abstract/` = **writing**; `src/` + `scripts/` = **how we produce runs**. Operational steps: [experiments/RUNBOOK.md](./experiments/RUNBOOK.md).

**Out of scope here:** cloud **infrastructure** (provisioning BigQuery/Snowflake/Databricks/Redshift, IAM, Terraform, bulk load into warehouses). That belongs in a **separate infra repo**; this repo only ships **benchmark scripts** that assume tables and credentials already exist ([experiments/OLAP_BENCHMARKS.md](./experiments/OLAP_BENCHMARKS.md)). Human paper runs: [experiments/OLAP_PAPER_RUNBOOK.md](./experiments/OLAP_PAPER_RUNBOOK.md).

**Sibling repos (scale):** **`paretoscan-infra`** (Terraform, warehouses), **`paretoscan-training`** (weights + training), **`paretoscan`** (benchmarks only). Overview: [experiments/MULTI_REPO_ARCHITECTURE.md](./experiments/MULTI_REPO_ARCHITECTURE.md). Training detail: [experiments/TRAINING_BOUNDARY.md](./experiments/TRAINING_BOUNDARY.md).

## Stated goal

Map **what is possible** for semantic queries in OLAP: the need is real, but **economical scale usually trades accuracy (or recall) for cost and latency**. Benchmark on the **same nominal workload** and report **how much quality is given up for how much spend and how much wall clock**, whether techniques work in **real engine integrations**, and **how cloud vendors actually expose** semantic predicates—not a claim that cheap, fast, and fully accurate coexist on the same frontier.

**Core research question:** On bounded, reproducible datasets and fixed SQL-shaped predicates, what are the **accuracy–cost–latency frontiers** for naive UDFs, small in-warehouse models, proxy approximation, cascades, and vendor-native AI paths across major OLAP systems?

## Target database systems

Experiments should eventually cover the same workloads across engines where feasible:

| Category | Systems |
|----------|---------|
| Hyperscaler OLAP | **Google** BigQuery, **AWS** (Redshift / Athena-style paths), **Microsoft** Synapse / Fabric SQL |
| Data platforms | **Databricks**, **Snowflake** |
| Open source OLAP | **ClickHouse** (priority open-source port after local lab) |

**Local lab today:** SQLite with Python-registered UDFs (`sem_filter`) and the Amazon Polarity dataset—fast, deterministic, no cloud spend. SQLite is a stand-in for “naive per-row semantic UDF” before multi-engine runs.

## Methodologies to compare (taxonomy)

Treat each as a **strategy** with a common interface (same query intent, same ground truth where labels exist):

1. **Naive semantic UDF** — model or API invoked for every row evaluated by the query (current SQLite + Julia baseline).
2. **System-One / Julia-style classifiers** — small discrete-choice models (e.g. [Julia-1](https://huggingface.co/SupersonicLabs/Julia-1)) suitable for CPU UDFs; implemented in `julia_filter.py`.
3. **LLM API per row** — optional upper-bound quality / cost baseline (use sparingly in benchmarks).
4. **Proxy approximation** — cheap scorer (lexical, embedding, tiny classifier) tuned for selectivity; expensive step only on survivors; report escalation rate vs. end-to-end F1/latency.
5. **Model cascading** — ordered stages with early exit (e.g. rules → proxy → Julia → LLM); report stage hit rates and total cost/latency.
6. **Engine-native semantic paths** — vendor features (Snowflake Cortex, Databricks AI functions, BigQuery remote functions / ML, etc.); include data movement and **dollar cost**, not inference ms alone.

Prompting variants (zero-shot vs few-shot) are an axis on top of a strategy, not a separate engine—see `julia_few_shot.py` and `scripts/eval/compare_julia.py`.

## Metrics reviewers expect

- **Latency:** p50/p95 wall clock vs table size and selectivity.
- **Cost:** $ per query or per 1M rows where cloud/API applies.
- **Quality:** precision, recall, F1 vs held-out labels (pattern: `scripts/eval/evaluate_julia.py` → `data/benchmark_runs/julia-1/<run_id>/metrics.json`).
- **Operational:** cold start, concurrency, failure policy (this repo’s SQL UDF path fails the query on inference errors; NULL input → NULL without inference).

Keep **workload, predicate definition, and labels** fixed across strategies so the contribution is **execution methodology**, not dataset novelty.

## What exists in the repo now

| Area | Location / notes |
|------|------------------|
| Experiment registry | `data/benchmark_runs/` — per-strategy `runs/<run_id>/`; `catalog.json`; [experiments/README.md](./experiments/README.md) |
| Julia UDF + Python API | `src/paretoscan/julia_filter.py` — `sem_filter` |
| Few-shot variant | `src/paretoscan/julia_few_shot.py` |
| Run layout + strategy taxonomy | `src/paretoscan/experiment_runs.py`, `src/paretoscan/strategy_registry.py` — **`model_taxonomy`** (System One vs decision model) on each run |
| Proxy-benchmark datasets | `data/proxy_benchmark/` via `scripts/data/download_proxy_benchmark_datasets.py` |
| Julia / TypeSafe / CLM eval | `scripts/eval/evaluate_julia.py`, `scripts/eval/evaluate_typesafe.py`, `scripts/eval/evaluate_clm.py`, `scripts/eval/compare_julia.py`, `scripts/catalog/list_experiment_runs.py` |
| Paper prose & venues | **`abstract/`** — contributor abstract, venue fit (`abstract/astar-venues-semantic-queries.md`); help edit, don’t run as code |

**Not built yet:** multi-engine adapters, proxy/cascade **strategies** in code, cloud **dollar** accounting on real bills.

## Suggested evolution (architecture)

When adding features, prefer:

- `src/paretoscan/strategies/` — shared predicate runner: inputs batch → labels + stats.
- `scripts/olap/benchmark_<engine>.py` — same query templates; engine-specific UDF registration; **always** write into `data/benchmark_runs/<strategy>/runs/<run_id>/` and refresh indexes.
- `data/benchmark_runs/` — canonical experiment record (see `experiments/README.md`); strategies include **`julia-1`**, **`typesafe-ai`**, and **`contrastive-lm`**.

Next practical milestones: **ClickHouse UDF parity** for `sem_filter`, **minimal proxy cascade on SQLite**, then cloud engines with identical workloads—each new strategy is a new folder under `benchmark_runs/`, same artifact shape, comparable rows in `catalog.json`.

## Publication intent

Primary fit: **systematic study** (taxonomy + controlled experiments)—target **VLDB PVLDB Experiments, Analysis & Benchmark** or **ICDE** experiments track. The narrative is **ParetoScan**: quantified **cost/latency vs. accuracy** frontiers for semantic filters in commercial OLAP, not a new model architecture paper.

| Material | Location |
|----------|----------|
| Contributor-facing abstract | `abstract/contributor-abstract.md` |
| Venue / framing notes | `abstract/astar-venues-semantic-queries.md` |
| Measured evidence | `data/benchmark_runs/` (local); cite run ids and `catalog.csv` in prose |

When editing `abstract/`, keep claims aligned with **completed runs** in `catalog.json` or clearly label pilots and targets.

## Agent reminders

- **Cursor / Cloud Agents:** paste tasks from [experiments/CURSOR_TASK_TEMPLATE.md](./experiments/CURSOR_TASK_TEMPLATE.md) (archetypes A–F: API eval, HF weights, proxy LR, other stacks, OLAP engines — see [experiments/OLAP_BENCHMARKS.md](./experiments/OLAP_BENCHMARKS.md)). Cloud builds use [`.cursor/environment.json`](./.cursor/environment.json) (`uv sync`). Project rule: [`.cursor/rules/research-cloud-agents.mdc`](./.cursor/rules/research-cloud-agents.mdc). **Smoke runs: at most 10 rows** (`src/paretoscan/smoke_defaults.py`); agents must pass `--samples 10` (never 5000 or 0) when exercising `evaluate_*` / `train_*`.
- **Default deliverable:** an experiment script + recorded run under `data/benchmark_runs/`, not a one-off CSV on the desktop.
- Do not expand scope into unrelated ML research; stay aligned with **semantic queries in databases** and fair cross-strategy benchmarks.
- **`abstract/`** is for paper text; **`data/benchmark_runs/`** is for numbers—keep them consistent.
- Expensive end-to-end runs belong in **scripts**; optional small `scripts/*.out.txt` smoke only; **tests** stay synthetic (see CODING_STANDARDS).
- Do not commit secrets (cloud keys) or large artifacts; use git-ignored `data/`.
