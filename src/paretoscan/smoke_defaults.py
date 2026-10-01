"""Minimal row counts for agent smoke runs, CI, and quick local checks.

Full benchmark defaults (e.g. evaluate_* --samples 5000) are for research runs
the human schedules. Cursor/Cloud agents must use these caps unless the user
explicitly asks for a larger sample or --samples 0 (full split).
"""

AGENT_EVAL_SAMPLES = 10
AGENT_TRAIN_SAMPLES = 10
AGENT_SMOKE_SEED = 42
