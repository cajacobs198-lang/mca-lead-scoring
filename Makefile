.DEFAULT_GOAL := help
VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: help setup data train score full api test clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Create venv and install dependencies
	python -m venv $(VENV) && $(VENV)/bin/pip install -r requirements.txt

data:  ## Generate synthetic MCA lead dataset
	$(PY) data/raw/generate_mca_leads.py

train: ## Run training pipeline
	$(PY) main.py --train

score: ## Run scoring pipeline
	$(PY) main.py --score

full: data ## Generate data + full pipeline
	$(PY) main.py --full

api:   ## Start FastAPI at http://localhost:8000
	$(PY) main.py --api

test:  ## Run test suite with coverage
	$(PY) -m pytest tests/ -v --tb=short

clean: ## Remove generated data and artifacts
	rm -rf data/processed/ data/output/ logs/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
