# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Workflow

1. Branch from `main` (`feat/…`, `fix/…`, `docs/…`).
2. Keep changes small, with tests. Any new feature must respect the forecast-origin contract in
   [docs/architecture.md](docs/architecture.md#the-forecast-origin-contract). The leakage tests
   will fail if it doesn't.
3. Run `make check` (ruff, mypy, pytest) before pushing.
4. Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`,
   `test:`, `refactor:`, `chore:`, `ci:`).
5. If a change moves the validation score, put before/after forward-validation numbers in the PR
   description. Decisions that change the system's shape get an ADR in `docs/adr/`.

## Experiments

Change `configs/default.yaml` (or a copy) rather than code where you can, and run
`traffic-demand train --run-name <name>`. Every run records its resolved config in
`artifacts/<name>/config.yaml`.
