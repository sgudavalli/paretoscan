# proxyapproximation

Research/experimentation project managed with [uv](https://docs.astral.sh/uv/).

See [CODING_STANDARDS.md](./CODING_STANDARDS.md) for how work here is
organized: notebook conventions, naming, code style, and dependency
management rules. Read it before adding a notebook or module.

## Quick start

```bash
uv sync                        # install/sync the environment
uv run jupyter lab             # work on notebooks
uv run ruff check .            # lint
uv run ruff format .           # format
uv run pytest                  # run tests
```

## Layout

```
src/proxyapproximation/   # reusable code imported by notebooks
notebooks/<topic-slug>/   # one directory per experiment/replication
tests/                    # pytest tests for src/
data/                     # git-ignored — local datasets/artifacts only
```
