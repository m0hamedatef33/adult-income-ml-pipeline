<div align="center">

# Adult Census Income — End-to-End ML Pipeline

**Production-style tabular machine learning project: 5-fold CV benchmarking, leak-free OOF threshold tuning, probability calibration, permutation importance, subgroup fairness audit, CLI, FastAPI service, Docker & GitHub Actions CI.**

![Python](https://img.shields.io/badge/Python-3.11%2B-38bdf8?style=for-the-badge&logo=python&logoColor=white&labelColor=0f172a)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline-f59e0b?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=0f172a)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference_API-34d399?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0f172a)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed?style=for-the-badge&logo=docker&logoColor=white&labelColor=0f172a)
[![CI](https://github.com/m0hamedatef33/adult-income-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/m0hamedatef33/adult-income-ml-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-818cf8?style=for-the-badge&labelColor=0f172a)](LICENSE)

</div>

---

## Overview

This repository upgrades my foundational notebook ([`Mohamedatef/projects/adult-census-income`](https://github.com/m0hamedatef33/Mohamedatef/tree/main/projects/adult-census-income)) into a modular, reproducible, production-style ML engineering project trained on the official **UCI Adult Census Income** dataset (OpenML `version=2`, **48,842** raw records → **48,790** deduplicated rows, **23.94%** earning `>50K`).

### Architecture

```mermaid
flowchart LR
  A["UCI Adult Data\n(OpenML v2 / CSV)"] --> B["Clean & Deduplicate\n(data.py)"]
  B --> C["Stratified Split\n80% Train / 20% Test"]
  C --> D["Feature Engineering &\nColumnTransformer (features.py)"]
  D --> E["5-Fold Stratified CV\n4 Candidate Models (train.py)"]
  E --> F["OOF Threshold Tuning\n(Zero Test Leakage)"]
  F --> G["Test Eval + Calibration\n+ Permutation Importance\n+ Fairness Audit"]
  G --> H["model.joblib\nmetrics.json + 6 Figures"]
  H --> I["CLI (predict.py)\nFastAPI + Docker (api.py)"]
```

---

## Key Results (Real Verified Runs)

All metrics below are generated directly from [`reports/metrics.json`](reports/metrics.json) with `random_state=42`, stratified split (`39,032` train / `9,758` test).

### 1. 5-Fold Stratified Cross-Validation Benchmark (Train Set Only)

| Model | ROC-AUC (mean ± std) | PR-AUC (Avg. Precision) | F1 Score | Accuracy |
|---|---:|---:|---:|---:|
| Dummy (`most_frequent`) | `0.5000 ± 0.0000` | `0.2394` | `0.0000` | `0.7606` |
| Logistic Regression (`balanced`) | `0.9056 ± 0.0011` | `0.7621` | `0.6784` | `0.8079` |
| Random Forest (`balanced_subsample`) | `0.9181 ± 0.0019` | `0.8062` | `0.6917` | `0.8163` |
| **HistGradientBoosting (Selected)** | **`0.9280 ± 0.0012`** | **`0.8277`** | **`0.7104`** | **`0.8726`** |

### 2. Held-Out Test Set Performance (9,758 Rows)

| Configuration | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `0.50` | `0.9022` | `0.7538` | `0.6762` | `0.5602` | `0.8527` | `0.8045` | `0.1312` |
| Random Forest | `0.50` | `0.9156` | `0.7974` | `0.6903` | `0.5722` | `0.8699` | `0.8132` | `0.1203` |
| HistGradientBoosting (default) | `0.50` | **`0.9260`** | **`0.8208`** | `0.7099` | `0.7724` | `0.6567` | **`0.8715`** | **`0.0897`** |
| **HistGradientBoosting (OOF-tuned)** | **`0.36`** | **`0.9260`** | **`0.8208`** | **`0.7256`** | `0.6796` | `0.7783` | `0.8591` | **`0.0897`** |

> Tuning the decision threshold strictly on **out-of-fold train predictions** (`0.50 → 0.36`) lifted held-out **F1** from **`0.7099` to `0.7256`** (`+0.0157`) and **Recall** from **`0.6567` to `0.7783`** (`+0.1216`) without touching the test set.

---

## Visual Reports

### Exploratory Data Analysis
![EDA Overview](reports/figures/eda_overview.png)

### Cross-Validation Benchmark & ROC / Precision-Recall Curves
![Model Comparison](reports/figures/model_comparison.png)
![ROC and PR Curves](reports/figures/roc_pr_curves.png)

### Confusion Matrix, Calibration & Permutation Feature Importance
![Confusion Matrix and Calibration](reports/figures/confusion_matrix_calibration.png)
![Permutation Feature Importance](reports/figures/feature_importance.png)

Top predictive features by permutation ROC-AUC drop: **`marital_status` (`0.0890`)**, **`capital_gain` (`0.0570`)**, **`age` (`0.0483`)**, **`education_num` (`0.0311`)**, **`capital_loss` (`0.0138`)**, and **`hours_per_week` (`0.0125`)**.

> **Dataset quirk verified during smoke testing:** In the 1994 UCI Adult Census data, `capital_gain` is heavily concentrated at discrete reported values rather than a smooth curve (e.g., `4650`/`5013` frequently co-occur with `<=50K`, while `5178`/`7688`/`15024` overwhelmingly co-occur with `>50K`). Tree-based models pick up these non-monotonic brackets faithfully, which is why global intuition checks should always be paired with dataset inspection.

---

## Responsible AI — Subgroup Slice Audit (`sex`)

Because historical census records encode socioeconomic disparities, subgroup performance on the held-out test set was audited at the tuned threshold (`0.36`):

| Subgroup | Count | True `>50K` Rate | Pred. `>50K` Rate | ROC-AUC | Accuracy | TPR | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Female | `3,232` | `10.40%` | `10.83%` | `0.9364` | `0.9282` | `0.6756` | `0.0425` | `0.6618` |
| Male | `6,526` | `30.65%` | `35.63%` | `0.9092` | `0.8249` | `0.7955` | `0.1622` | `0.7357` |

![Fairness Slice Analysis](reports/figures/fairness_slice_analysis.png)

**Takeaway:** Ranking quality (`ROC-AUC`) is strong across both groups, yet a single global threshold yields noticeably different `TPR` (`0.6756` vs `0.7955`) and `FPR` (`0.0425` vs `0.1622`). This model is strictly for **educational benchmarking and ML engineering demonstration** — do not deploy it for credit, hiring, or high-impact decisions.

---

## Quick Start

### 1. Install & Train
```bash
git clone https://github.com/m0hamedatef33/adult-income-ml-pipeline.git
cd adult-income-ml-pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation

# Run full 5-fold CV benchmark, OOF threshold tuning, fairness audit & plot export
python -m adult_income.train --output-dir .
```

### 2. Run Tests & Linting
```bash
ruff check src tests
pytest -v
```

### 3. CLI Inference
```bash
python -m adult_income.predict --model models/model.joblib --json sample.json
```

### 4. FastAPI Inference Service
```bash
uvicorn adult_income.api:app --reload --port 8000
# Interactive Swagger docs: http://localhost:8000/docs
```

Endpoints:
- `GET /health` — service status
- `GET /model-info` — active model name, tuned threshold, test ROC-AUC, and feature schema
- `POST /predict` — single record prediction (`probability_gt_50k`, `prediction`, `threshold_used`)
- `POST /predict/batch` — batch scoring (up to 500 records)

### 5. Docker
```bash
docker build -t adult-income-ml-api .
docker run --rm -p 8000:8000 -v $(pwd)/models:/app/models adult-income-ml-api
```

---

## Project Structure

```text
adult-income-ml-pipeline/
├── .github/workflows/ci.yml    # GitHub Actions: Ruff + pytest (Py 3.11 & 3.12) + metrics check
├── src/adult_income/
│   ├── data.py                 # OpenML/CSV loader, schema normalization, cleaning, split
│   ├── features.py             # AdultFeatureEngineer + leak-free ColumnTransformer
│   ├── train.py                # 5-fold CV benchmark, OOF threshold tuning, audit & 6 plots
│   ├── predict.py              # CLI inference helper
│   └── api.py                  # FastAPI + Pydantic v2 inference service
├── tests/test_pipeline.py      # Deterministic unit & integration tests
├── reports/
│   ├── metrics.json            # Full reproducible evaluation output
│   └── figures/                # 6 generated EDA, benchmark, calibration & fairness figures
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Author

**Mohamed Atef** — Fourth-year Electronics & Communications Engineering student · R&D Engineer @ ElAraby Group  
[Portfolio](https://m0hamedatef33.github.io) · [GitHub](https://github.com/m0hamedatef33) · [Email](mailto:mohamedatefmohamed53@gmail.com)
