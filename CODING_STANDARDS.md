# Coding Standards — proxyapproximation

This repo is a research/experimentation project driven largely by automated
tasks (Hermes Kanban → `qwen-docker` worker → PR). These standards exist so
every task produces consistent, mergeable output without a human having to
fix style/structure issues on every PR.

## Scope

This project is for **code tasks only** — experiments, replications,
analysis, tooling. Notes, open questions, and prose live elsewhere (agent
memory / your notes app), not in this repo.

## Environment & dependency management: uv only

- **uv** is the only supported way to manage Python and dependencies here.
  Never use `pip install`, `pip freeze`, `conda`, or a hand-edited
  `requirements.txt` as the source of truth.
- The project is a single `uv` workspace rooted at this repo's `pyproject.toml`.
- Common commands:
  - `uv sync` — install/sync the environment from `pyproject.toml` + `uv.lock`.
  - `uv add <package>` — add a runtime dependency (updates `pyproject.toml` + lock).
  - `uv add --dev <package>` — add a dev-only dependency (linters, test tools).
  - `uv run <command>` — run anything (scripts, notebooks, pytest) inside the
    managed environment; never invoke a bare `python`/`jupyter` from outside `uv run`.
  - `uv run jupyter lab` / `uv run jupyter execute notebook.ipynb` — notebooks
    always run through the uv-managed kernel, so results are reproducible.
- `uv.lock` is committed. Every task that adds a dependency must run `uv sync`
  (or `uv add`) so the lock file is updated in the same PR — a PR that edits
  `pyproject.toml` without an updated `uv.lock` is incomplete.
- Pin a Python version with `uv python pin <version>` if a task needs one
  version specifically; otherwise use whatever `.python-version` at the repo
  root already specifies.

## Notebooks are the default deliverable for experiments

- Any task that replicates a test, runs an experiment, or explores a result
  produces a **Jupyter notebook** (`.ipynb`), not a bare `.py` script left to
  print output to a terminal. The notebook itself is the evidence of what
  was run and what it produced.
- Every notebook must:
  - Run top-to-bottom without manual intervention (`uv run jupyter execute
    notebook.ipynb` should succeed clean, in CI or by hand, before the PR is
    opened).
  - Start with a short markdown cell: what this notebook does, what it
    replicates/tests, and any inputs it expects.
  - Keep cell outputs **committed** (don't strip outputs) so the notebook is
    self-contained evidence, not just code — a reviewer should be able to
    read the notebook and see the result without re-running it.
  - Avoid hidden state: no cell that only works if run out of order. If a
    notebook depends on a specific run order, that's a bug in the notebook.
- Supporting code that a notebook needs and that's genuinely reusable
  (helpers, parsing, plotting) belongs in a small importable module under
  `src/`, imported into the notebook — don't paste large reusable functions
  directly into notebook cells.

## Naming conventions

- **Files/dirs**: `lower-kebab-case` for notebook and experiment directories
  (`notebooks/rlhf-scaling-replication/`), `snake_case.py` for Python modules
  — matches standard Python module-naming, so imports stay clean.
  Never use spaces, capital letters, or dates-as-names (`test1.ipynb`,
  `Untitled.ipynb`, `new_notebook_v2.ipynb` are all rejected in review)
- **Notebooks**: name the file after what it does, not who made it or when:
  `<topic-or-paper-slug>.ipynb` (e.g. `grpo-kl-penalty-ablation.ipynb`), placed
  under `notebooks/<topic-slug>/`.
- **Branches** (created automatically by Kanban tasks): the existing
  `wt/<task-id>` / `<board>/<task-id>-<slug>` pattern is fine as-is; don't
  rename branches mid-task.
- **Python identifiers**: standard PEP 8 — `snake_case` for functions/vars,
  `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants/config.
- **Commit messages / PR titles**: imperative, present tense, no trailing
  period — `"Add GRPO ablation notebook"`, not `"Added..."` or `"adds..."`.

## Code style

- Format with `ruff format`; lint with `ruff check` (both run via
  `uv run ruff format .` / `uv run ruff check .`). Fix lint errors before
  opening a PR — don't leave a red `ruff check` for review.
- Type hints on public function signatures in `src/` modules; not required
  inside notebook cells.
- No bare `except:` — catch specific exceptions, or `except Exception as e:`
  with a comment on why it's broad.
- Keep notebook cells short and single-purpose: one logical step per cell
  (load data → one cell, run experiment → one cell, plot result → one cell),
  not one giant cell doing everything.
- Don't commit large data files or model checkpoints directly. Put them
  under a `data/` or `artifacts/` directory that's git-ignored, and note in
  the notebook's intro cell where the data came from / how to regenerate it.

## Repo layout

```
proxyapproximation/
├── pyproject.toml          # uv-managed project + dependency manifest
├── uv.lock                 # committed lock file
├── src/
│   └── proxyapproximation/ # reusable importable code (helpers used by notebooks)
├── notebooks/
│   └── <topic-slug>/
│       └── <topic-slug>.ipynb
├── tests/                  # pytest tests for anything in src/
└── data/                   # git-ignored; local datasets/artifacts only
```

## PR expectations

Every task-generated PR should, before being opened:
1. Pass `uv run ruff check .` and `uv run ruff format --check .` cleanly.
2. If it adds/changes a notebook, have been executed end-to-end with
   `uv run jupyter execute <notebook>.ipynb` and committed with outputs.
3. Have a PR description stating what was replicated/tested and the result,
   not just "added notebook."
