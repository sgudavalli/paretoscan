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
- A notebook is not done when the code is written — it's done when someone
  can open the file and immediately see the real result, with zero setup
  beyond `uv sync`. Concretely, before a task/PR is considered complete:
  - Run it for real: `uv run jupyter execute --inplace <notebook>.ipynb`
    must complete with no errors, using the actual environment from
    `uv sync` — not a mocked/stubbed run, not "should work."
  - Save it with outputs attached (the `--inplace` execution embeds them in
    the `.ipynb` JSON) and commit that version. Never commit a notebook with
    empty/stripped output cells — that defeats the entire point: "open the
    notebook, see the result," not "open the notebook, run it yourself, hope
    it reproduces."
  - Start with a short markdown cell: what this notebook does, which Kanban
    task it fulfills, and any inputs it expects.
  - Avoid hidden state: no cell that only works if run out of order — a
    fresh top-to-bottom `jupyter execute` run must reproduce the same
    result. If a notebook depends on a specific run order, that's a bug.
  - The final 1-2 cells should surface the headline result plainly (a
    printed number/table, or a rendered plot) — don't bury the answer
    inside a cell that also does five other things.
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
- **Notebooks**: every notebook that fulfills a Kanban task is named with
  that task's id as a prefix, followed by a short topic slug:
  `<task-id>-<topic-slug>.ipynb` (e.g. `t_336d3f16-grpo-kl-penalty-ablation.ipynb`),
  placed under `notebooks/<task-id>-<topic-slug>/`. The task id makes it
  trivial to trace a notebook back to the request that produced it —
  never drop it, even if the topic name feels sufficient on its own.
  A notebook created outside of any Kanban task (rare — most notebook work
  should be task-driven) uses just `<topic-slug>.ipynb`.
- **Branches** (created automatically by Kanban tasks): the existing
  `wt/<task-id>` / `<board>/<task-id>-<slug>` pattern is fine as-is; don't
  rename branches mid-task.
- **Python identifiers**: standard PEP 8 — `snake_case` for functions/vars,
  `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants/config.
- **Commit messages / PR titles**: imperative, present tense, no trailing
  period — `"Add GRPO ablation notebook"`, not `"Added..."` or `"adds..."`.

## Testing standards

`src/` code gets real tests, written and run the way a developer would —
`qwen-docker` is expected to write `tests/` alongside any module it adds
and run them with `uv run pytest` before opening the PR, same as it runs
notebooks. But tests must stay cheap and self-contained:

- **Never download real datasets, models, or external files inside a
  test.** No test may make a network call, hit an API, or pull anything
  from the internet or a paper corpus. If code under test needs data,
  the test supplies a small synthetic/fixture version of it (a few rows,
  a tiny in-memory array, a fixture file checked into `tests/fixtures/`
  in the low KB range) — never the real, full-size thing.
- Mock or stub anything that would otherwise be slow or costly: model
  inference, embedding calls, GPU work, remote services. Tests verify
  logic (parsing, transforms, edge cases, correctness of a computation),
  not that a real model/download pipeline works end-to-end — that's what
  the notebook is for, run once by hand, not on every test run.
- A test suite should run in seconds, not minutes. If a test needs more
  than a couple seconds or any real data to prove a function works, that's
  a sign that either the function needs mocking/fixture data, or the check
  belongs in the notebook's own assertions instead of `tests/`.
- It's fine — expected, even — for a notebook to do the expensive real
  work (real corpus queries, real model calls) since that's a one-time,
  human-reviewed run. Keep that expense out of `pytest`, which the worker
  and any future CI will re-run repeatedly.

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
│   └── <task-id>-<topic-slug>/
│       └── <task-id>-<topic-slug>.ipynb
├── tests/                  # pytest tests for anything in src/
└── data/                   # git-ignored; local datasets/artifacts only
```

## PR expectations

Every task-generated PR should, before being opened:
1. Pass `uv run ruff check .` and `uv run ruff format --check .` cleanly.
2. Pass `uv run pytest` cleanly — with no network calls or real data
   downloads inside any test (see Testing standards above).
3. If it adds/changes a notebook, have been executed end-to-end with
   `uv run jupyter execute --inplace <notebook>.ipynb` and committed with
   outputs attached — opening the file must show the real result immediately,
   no re-run required.
4. Name the notebook `<task-id>-<topic-slug>.ipynb` so it traces back to the
   Kanban task that requested it.
5. Have a PR description stating what was replicated/tested and the result,
   not just "added notebook."
