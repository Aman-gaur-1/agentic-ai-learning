# Repository guidance

## Organization

- Put focused, runnable lessons in `learning/NN-topic/` and keep each lesson's local data beside it under `data/`.
- Put complete, user-facing applications in `projects/`; use descriptive filenames such as `app.py`, `agent.py`, `job_search.py`, and `cli.py`.
- Put alternative implementations and unfinished experiments in `experiments/`.
- Store project documentation in the relevant module or project `README.md`; keep slide decks and broader references in `docs/`.
- Put automated tests in `tests/`. A file named `test_*.py` must contain tests, not an application.

## Python and dependencies

- Target Python 3.12. Keep runtime and development dependencies in `pyproject.toml`, and commit the generated `uv.lock`.
- Use `uv run` for documented commands and CI checks. Do not add a second independently maintained dependency list.
- Resolve `.env` and sample data paths from the source file location, not the current working directory.
- Never commit credentials or real secret values. Update `.env.example` with placeholder names when configuration changes.

## Code and documentation

- Keep learning examples small and preserve comments that explain the concept being taught.
- Prefer direct, typed functions for logic that can be tested without a model or network.
- Validate tool inputs in code; prompts are not input validation.
- Keep external service calls behind functions that tests can mock.
- Document whether each feature is implemented, experimental, or planned. Do not describe planned work as available.
- When moving or renaming files, update all README links and run commands in the same change.

## Checks

Run these before opening a pull request:

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Unit tests must not call paid model APIs or modify remote databases. RAG ingestion tests should cover deterministic IDs and formatting only.
