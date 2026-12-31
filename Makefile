# Makefile — a simple menu of project commands.
#
# Instead of memorising long commands, you run `make <target>`. Type `make`
# or `make help` to list everything. This is the front door to the project.

.DEFAULT_GOAL := help
# Pick a Python the ML libraries have wheels for. Very new releases (e.g. 3.14)
# often don't yet have prebuilt wheels for numpy/scikit-learn, so we prefer a
# known-good 3.12/3.11 if present, falling back to whatever `python3` is.
PYTHON ?= $(shell command -v python3.12 || command -v python3.11 || command -v python3)
VENV := .venv
BIN := $(VENV)/bin

.PHONY: help venv install train serve test lint format drift mlflow-ui \
        docker-build docker-up docker-down clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	 awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

venv:  ## Create a local virtual environment in .venv
	$(PYTHON) -m venv $(VENV)
	@echo "Created $(VENV). Now run: make install"

install:  ## Install all dev dependencies into the virtualenv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install -e .

train:  ## Train the model and log the run to MLflow
	$(BIN)/python -m churn.train

serve:  ## Run the prediction API locally at http://localhost:8000
	$(BIN)/uvicorn churn.api.main:app --reload --host 0.0.0.0 --port 8000

test:  ## Run the test suite
	$(BIN)/pytest

lint:  ## Check code style and common bugs
	$(BIN)/ruff check src tests

format:  ## Auto-format the code
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

drift:  ## Generate the Evidently data-drift report
	$(BIN)/pip install -r requirements-monitoring.txt
	$(BIN)/python monitoring/drift_report.py

mlflow-ui:  ## Open the MLflow experiment-tracking UI at http://localhost:5000
	$(BIN)/mlflow ui --backend-store-uri $(PWD)/mlruns --port 5000

docker-build:  ## Build the API Docker image
	docker build -t churn-api .

docker-up:  ## Start the whole stack (API + MLflow + Prometheus + Grafana)
	docker compose up --build

docker-down:  ## Stop the whole stack
	docker compose down

clean:  ## Remove generated models, data, and caches
	rm -rf models/*.joblib models/*.json data/*.csv mlruns \
	       monitoring/drift_report.html .pytest_cache \
	       $(shell find . -type d -name __pycache__)
	@echo "Cleaned."
