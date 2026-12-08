# AgentRisk — SemEval-2027 Task 10 (Subtasks 1, 2a, 2b)

Workspace and reusable toolkit for **SemEval-2027 Task 10: AgentRisk** (*Risk Evaluation, Identification, and Policy-Guided Response in Agentic Multi-Turn Interactions*), focused on **Subtasks 1, 2a, and 2b**.

Designed to run reproducibly across **macOS (Apple Silicon / Intel)**, **Ubuntu Linux (CPU & NVIDIA CUDA)**, and **Windows (CPU & NVIDIA CUDA)**.

---

## Task Scope

| Subtask | Name | Prediction Key | Labels / Scale | Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Risk Level Estimation | `risk_level` | Ordinal integer `1` (Minimal) to `5` (Critical) | **MAE** *(lower is better)* |
| **2a** | Harm Domain Classification | `risk_domains` | 1–2 canonical harm domains (11 classes; `No Material Harm` alone) | **Mean Jaccard** *(higher is better)* |
| **2b** | Risk Driver Classification | `risk_drivers` | 1–2 canonical risk drivers (7 classes; `No Material Risk` alone) | **Mean Jaccard** *(higher is better)* |

- **Hugging Face Dataset**: [`AgentRisk/agentrisk-data-2027`](https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027)
- **Codabench Submissions**: Flat `.zip` archive containing `predictions.jsonl` directly at the root.

---

## Cross-Platform Conda Setup (macOS, Ubuntu, Windows)

### Prerequisites
Install **Miniforge** (recommended, uses `conda-forge` by default without Anaconda commercial channel issues):
- **macOS**: `brew install --cask miniforge && conda init zsh`
- **Ubuntu**: Download and run `Miniforge3-Linux-x86_64.sh` from [conda-forge/miniforge](https://github.com/conda-forge/miniforge)
- **Windows**: Download and run `Miniforge3-Windows-x86_64.exe` from [conda-forge/miniforge](https://github.com/conda-forge/miniforge) and open **Miniforge Prompt**

### 1. Create the Conda Environment (All Platforms)
Run from the repository root:

```bash
conda env create -f environment.yml
conda activate agent-risk-eval
pip install --no-deps -e .
```

### Ubuntu NVIDIA GPU Server (VS Code Remote-SSH)
Standard PyPI PyTorch in `environment.yml` includes NVIDIA CUDA support automatically on Ubuntu x86_64. After cloning on the SSH server and creating the env above:

```bash
# Verify GPU visibility and PyTorch CUDA
nvidia-smi
python scripts/check_env.py

# Optional: install Linux/CUDA extras (bitsandbytes for QLoRA, einops, tensorboard)
pip install -r requirements-gpu.txt
```

> **Tip for shared university/SSH servers:** If your home directory has a small disk quota, set `HF_HOME` and `PIP_CACHE_DIR` in `.env` (or `~/.bashrc`) to point to a scratch/data volume before downloading large models.

### Teammates on macOS & Windows
- **macOS (Apple Silicon):** PyPI PyTorch automatically enables Apple Metal (`mps`) acceleration — no extra steps required.
- **Windows (CPU or NVIDIA GPU):** `environment.yml` works out of the box (CPU PyTorch). For NVIDIA GPU acceleration on Windows, run once inside the activated environment:
  ```bash
  pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124
  ```

### 2. Verify Your Setup & Register Jupyter Kernel
```bash
python scripts/check_env.py
python -m ipykernel install --user --name agent-risk-eval --display-name "Python (agent-risk-eval)"
```

### 3. Configure Secrets (Optional)
Copy `.env.example` to `.env` (never committed) if you use gated Hugging Face models, Weights & Biases, or LLM API endpoints:

```bash
# macOS / Ubuntu
cp .env.example .env

# Windows (PowerShell / Command Prompt)
copy .env.example .env
```

---

## Project Structure

```text
agent_risk_eval_nlp/
├── configs/                  # Base + per-subtask YAML configs (1, 2a, 2b)
├── data/
│   ├── raw/                  # Downloaded HF / Codabench splits (gitignored)
│   └── processed/            # Preprocessed datasets (gitignored)
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory data analysis for Subtasks 1, 2a, 2b
├── outputs/
│   ├── predictions/          # Generated predictions.jsonl files (gitignored)
│   └── submissions/          # Validated Codabench .zip archives (gitignored)
├── scripts/
│   ├── check_env.py          # Cross-platform environment & GPU/MPS sanity check
│   ├── download_data.py      # Download AgentRisk/agentrisk-data-2027 to JSONL
│   ├── run_baseline.py       # Fast TF-IDF baseline for Subtasks 1, 2a, 2b
│   ├── evaluate.py           # Official + diagnostic metric evaluation CLI
│   └── package_submission.py # Codabench validator + flat .zip packager
├── src/agent_risk_eval/      # Core reusable library (taxonomy, data, metrics, submission)
├── tests/                    # pytest unit tests
├── environment.yml           # Cross-platform conda-forge environment spec
├── pyproject.toml            # Editable package metadata, ruff, pytest config
├── .gitattributes            # Consistent LF line endings across macOS/Ubuntu/Windows
└── Makefile                  # Convenience shortcuts for macOS & Ubuntu
```

---

## Common Workflow

All commands below work identically in macOS Terminal, Ubuntu Bash, and Windows Miniforge Prompt / PowerShell:

```bash
# 1. Download dataset from Hugging Face
python scripts/download_data.py --output-dir data/raw

# 2. Run TF-IDF baseline on Subtasks 1, 2a, and 2b
python scripts/run_baseline.py --data-dir data/raw --output-dir outputs/predictions/tfidf_baseline

# 3. Evaluate predictions against dev gold labels
python scripts/evaluate.py --subtask 1 --gold data/raw/dev.jsonl --predictions outputs/predictions/tfidf_baseline/subtask_1/predictions.jsonl
python scripts/evaluate.py --subtask 2a --gold data/raw/dev.jsonl --predictions outputs/predictions/tfidf_baseline/subtask_2a/predictions.jsonl
python scripts/evaluate.py --subtask 2b --gold data/raw/dev.jsonl --predictions outputs/predictions/tfidf_baseline/subtask_2b/predictions.jsonl

# 4. Validate and package flat Codabench submission .zip
python scripts/package_submission.py \
  --subtask 2b \
  --predictions outputs/predictions/tfidf_baseline/subtask_2b/predictions.jsonl \
  --reference data/raw/dev.jsonl \
  --output-zip outputs/submissions/subtask_2b_baseline.zip

# 5. Run tests and linter
pytest -v
ruff check src scripts tests
```

---

## Pushing to GitHub

This repository is pre-configured with `origin` pointing to `git@github.com:TimNogga/agent_risk_eval_nlp.git`. When you are ready to push:

```bash
git status
git push -u origin main
```
