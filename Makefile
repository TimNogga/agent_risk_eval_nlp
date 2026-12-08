ENV_NAME ?= agent-risk-eval
PYTHON ?= conda run -n $(ENV_NAME) python

.PHONY: help env-create env-update install-pkg check-env kernel download-data baseline test lint format

help:
	@echo "Available targets (macOS / Ubuntu; Windows users can run the underlying conda/python commands directly):"
	@echo "  make env-create     Create conda environment ($(ENV_NAME)) from environment.yml + editable install"
	@echo "  make env-update     Update conda environment from environment.yml"
	@echo "  make install-pkg    Install local package in editable mode"
	@echo "  make check-env      Verify packages and hardware acceleration (MPS/CUDA/CPU)"
	@echo "  make kernel         Register Jupyter kernel for $(ENV_NAME)"
	@echo "  make download-data  Download AgentRisk/agentrisk-data-2027 into data/raw/"
	@echo "  make baseline       Run TF-IDF baseline on Subtasks 1, 2a, and 2b"
	@echo "  make test           Run unit tests with pytest"
	@echo "  make lint           Run ruff linter"

env-create:
	conda env create -f environment.yml
	$(PYTHON) -m pip install --no-deps -e .

env-update:
	conda env update -n $(ENV_NAME) -f environment.yml --prune
	$(PYTHON) -m pip install --no-deps -e .

install-pkg:
	$(PYTHON) -m pip install --no-deps -e .

check-env:
	$(PYTHON) scripts/check_env.py

kernel:
	$(PYTHON) -m ipykernel install --user --name $(ENV_NAME) --display-name "Python ($(ENV_NAME))"

download-data:
	$(PYTHON) scripts/download_data.py --output-dir data/raw

baseline:
	$(PYTHON) scripts/run_baseline.py --data-dir data/raw --output-dir outputs/predictions/tfidf_baseline

test:
	$(PYTHON) -m pytest -v

lint:
	conda run -n $(ENV_NAME) ruff check src scripts tests

format:
	conda run -n $(ENV_NAME) ruff format src scripts tests
