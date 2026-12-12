.PHONY: help install install-dev test lint typecheck format clean serve train retrain drift-check bench evaluate docker k8s-render

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	pip install -r requirements.txt

install-dev: ## Install package + dev tooling
	pip install -r requirements.txt && pip install -e ".[dev]"

test: ## Run test suite with coverage
	pytest tests/ -v --tb=short --cov=fraud_detector --cov-report=term-missing

lint: ## Run ruff
	ruff check src tests benchmarks

typecheck: ## mypy --strict on the whole package (config in pyproject.toml)
	mypy

format: ## Format code
	ruff format src tests benchmarks

clean: ## Clean artifacts
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info .coverage coverage.xml

serve: ## Start API server (serves models:/customs-fraud-detector@champion, falls back to artifacts/model_latest)
	uvicorn fraud_detector.api.app:app --host 0.0.0.0 --port 8000 --reload

data/train.parquet:
	python -m fraud_detector generate-data --rows 50000 --seed 7 --out $@

train: data/train.parquet ## Train on synthetic data, register as @challenger, export local copy
	python -m fraud_detector train --data data/train.parquet --export-dir artifacts/model_latest

retrain: data/train.parquet ## Train challenger, compare on holdout, promote to @champion if better
	python -m fraud_detector retrain --trigger manual --data data/train.parquet

drift-check: ## Drift of a shifted synthetic window vs the champion's training reference
	python -m fraud_detector generate-data --rows 5000 --seed 21 --value-scale 1.8 --out data/current.parquet
	python -m fraud_detector drift-check --current data/current.parquet

evaluate: ## Reproduce README model metrics (synthetic data)
	python benchmarks/evaluate_synthetic.py --output benchmarks/results/evaluation.json

bench: ## Reproduce README serving latency (synthetic data)
	python benchmarks/bench_serving.py --output benchmarks/results/serving.json

docker: ## Build the container image
	docker build -t trade-fraud-intelligence:dev .

k8s-render: ## Render the kustomizations
	kubectl kustomize deploy/k8s/base
	kubectl kustomize deploy/k8s/overlays/openshift
