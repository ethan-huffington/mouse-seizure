# CLAUDE.md

Agent instructions for this repo. Project rules live in
[.specify/memory/constitution.md](.specify/memory/constitution.md); feature specs and plans
live in `specs/`. Read the constitution before planning or writing code.

## Status

v2 complete (features 001–009). The write-up is in `docs/`; its generated blocks are
written by `experiments/make_writeup.py`. v1 is archived at git tag `v1-complete` (worktree
`../mouse-seizure-v1`). Consult it for reference only; do not copy code from it without a spec
that calls for it.

## Workflow

- Spec Kit: `/speckit-specify` → `/speckit-clarify` → `/speckit-plan` → `/speckit-tasks` →
  `/speckit-implement`, one feature at a time.
- Do not commit. Give the user the git commands; the user commits and pushes.
- Keep answers concise and matter-of-fact.

## Commands

```bash
uv run pytest
ruff check --fix && ruff format
uv add <pkg>            # never pip; never hand-edit dependency tables
caffeinate -s uv run python experiments/<script>.py   # long runs
```

## Hygiene (public repo)

Never commit anything under `data/` or `artifacts/` (this includes the MLflow store in
`artifacts/mlflow/`), Optuna SQLite files, the source PDF, or `data_source_login.md`.
