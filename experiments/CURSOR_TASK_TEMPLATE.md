# Cursor / Cloud Agent task template

Copy the block below into a **Cloud** or **local Agent** chat. Replace the bracketed sections.

---

## Paste this

```
You are working in the ParetoScan research repo (semantic filters in OLAP — accuracy vs cost/latency).

Read first: AGENTS.md, CODING_STANDARDS.md, experiments/RUNBOOK.md.

Task type: [library | experiment | docs]
Task: [one sentence — what you want]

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
3. Add secrets in the dashboard (not in git): `HF_TOKEN`, `TYPESAFE_API_KEY`, etc. — see `.env.example`.
4. Start tasks with **Cloud** selected; enable **open PR when done** if you want review without local push.
5. Heavy evals still need datasets under `data/` on the agent machine — prompt `download_proxy_benchmark_datasets.py --only …` or run benchmarks locally.
