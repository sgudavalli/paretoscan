# Research task (ParetoScan)

Use the task block in `experiments/CURSOR_TASK_TEMPLATE.md`.

Ask the user which task type applies (**library**, **experiment**, or **docs**) and the one-line task if they did not include it. Then follow `experiments/CURSOR_TASK_TEMPLATE.md`: read `AGENTS.md` and `CODING_STANDARDS.md`, use `uv` only, run pytest for library work.

For any script-based verification, cap at **10 rows** (`smoke_defaults`; `--samples 10 --seed 42`). Never run full splits or script default sample sizes unless the user explicitly requested them.

Open a PR with `gh` only when the user asked for a PR.
