PY ?= python
export PYTHONPATH := src

.PHONY: install test lint run plots bench all

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

run:
	$(PY) -m experiments.run_experiments

plots:
	$(PY) -m experiments.plots

bench:
	$(PY) -m experiments.bench_book

all: lint test run plots
