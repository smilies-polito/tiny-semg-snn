# Targets call plain `python`, `pytest` and `ruff`: run them inside the environment, `uv run make <target>`.
.PHONY: help test lint

test:
	pytest -q

lint:
	ruff check src tests

help:
	@echo "  make test    the fast tests (CPU, seconds)"
	@echo "  make lint    ruff"
