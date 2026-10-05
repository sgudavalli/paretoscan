# Scripts layout

Runnable entry points live in **subfolders** by role. Reusable logic stays in `src/paretoscan/`.

| Folder | Purpose | Examples |
|--------|---------|----------|
| **`data/`** | Download or prepare benchmark inputs | `download_proxy_benchmark_datasets.py` |
| **`eval/`** | Strategy evals → `data/benchmark_runs/<strategy>/` | `evaluate_julia.py`, `evaluate_typesafe.py`, `compare_julia.py` |
| **`olap/`** | Cloud OLAP S0 (`paretoscan-olap-v1`) — start [AGENTS.md](../AGENTS.md) | `benchmark_bigquery.py`, `benchmark_warehouse.py`, `run_all_olap_smoke.sh` |
| **`catalog/`** | List, clean, plot, backfill runs | `list_experiment_runs.py`, `plot_strategy_compare.py` |
| **`orchestration/`** | Multi-step pilots | `run_banking77_n500.py` |
| **`demos/`** | Smoke tests, SQLite lab, local servers | `julia_hello_world.py`, `clm_local_embed_server.py` |
| **`smoke/`** | Optional committed console captures | `*.out.txt` |

Run from repo root:

```bash
uv run python scripts/eval/evaluate_julia.py --samples 10 --seed 42
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --strategy s0 --samples 10 --seed 42
```

Docs: [AGENTS.md](../AGENTS.md), [scripts/olap/AUTH_PROGRAMMATIC.md](olap/AUTH_PROGRAMMATIC.md), [experiments/OLAP_BENCHMARKS.md](../experiments/OLAP_BENCHMARKS.md).
