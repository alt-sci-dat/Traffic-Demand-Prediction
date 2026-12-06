.PHONY: install train validate test lint format typecheck check ablation horizon figures reproduce clean

install:      ## install package with dev tools
	pip install -e ".[dev]"

train:        ## full run: validate, fit, write artifacts/v1.0.0
	traffic-demand train --run-name v1.0.0

validate:     ## forward validation only
	traffic-demand validate

ablation:
	python scripts/ablation.py

horizon:
	python scripts/horizon_analysis.py

figures:
	python scripts/make_figures.py

reproduce: train ablation horizon figures   ## regenerate every reported number and figure

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

typecheck:
	mypy src

test:
	pytest

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache catboost_info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
