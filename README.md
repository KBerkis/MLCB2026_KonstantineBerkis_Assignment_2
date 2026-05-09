# MLCB 2026 — Assignment 2: Heart Disease Classification

**Machine Learning in Computational Biology**

## Overview

Binary classification of heart disease using nested cross-validation, hyperparameter tuning, feature selection, and model interpretation via SHAP values. The final trained model is saved as a deployable `.pkl` pipeline.

## Repository Structure

```
.
├── notebooks/
│   ├── 01_eda.ipynb                  # Task 1 — Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb        # Task 2 — Preprocessing Pipeline
│   ├── 03_algorithm_comparison.ipynb # Task 3 — Algorithm Comparison (default HP)
│   ├── 04_nested_cv.ipynb            # Task 3 — Repeated Nested CV & Winner Selection
│   ├── 05_feature_selection.ipynb    # Task 4 — Feature Selection
│   ├── 06_final_model.ipynb          # Task 5 — Final Model + SHAP
│   └── 07_bonus_error_analysis.ipynb # Bonus — Error Analysis
├── src/
│   ├── nested_cv.py                  # NestedCV class (inner + outer loop)
│   ├── preprocessing.py              # Preprocessing pipeline helpers
│   └── utils.py                      # Metrics, plotting, bootstrap CI helpers
├── models/
│   └── final_model.pkl               # Final trained pipeline (Task 5.2)
├── data/                             # Place dataset here (not committed)
│   └── .gitkeep
├── reports/                          # Technical report (PDF/docx)
│   └── .gitkeep
├── requirements.txt
├── .gitignore
└── README.md
```

## Tasks

| Task | Description |
|------|-------------|
| 1 | Exploratory Data Analysis |
| 2 | Preprocessing Pipeline + diagram |
| 3.1 | Implement Repeated Nested CV class |
| 3.2 | Algorithm comparison (LR, GNB, LDA, RF, LightGBM, XGBoost, CatBoost) |
| 4 | Model-agnostic feature selection inside rnCV |
| 5.1 | Final hyperparameter selection via CV(5) on full dataset |
| 5.2 | Train & save final model pipeline as `.pkl` |
| 5.3 | SHAP interpretation |
| Bonus | Error analysis on misclassified samples |

## Algorithms Evaluated

- Logistic Regression with Elastic Net regularization
- Gaussian Naive Bayes
- Linear Discriminant Analysis
- Random Forests
- LightGBM
- XGBoost
- CatBoost

## Metrics

MCC, AUC-ROC, Balanced Accuracy, F1, Recall, Specificity, Precision, PR-AUC

## Setup

```bash
pip install -r requirements.txt
```

## Running the Competition Model

```python
import pickle

with open("models/final_model.pkl", "rb") as f:
    model = pickle.load(f)

predictions = model.predict(X_raw)  # accepts raw, unprocessed input
```

## Nested CV Configuration

- Outer loop: N=5 folds, R=10 repetitions (50 evaluation points per metric)
- Inner loop: K=3 folds, Optuna hyperparameter tuning (≤50 trials)
- Winner selection: median metric across 50 outer-fold evaluations
