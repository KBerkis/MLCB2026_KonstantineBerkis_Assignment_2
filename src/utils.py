"""
utils.py
--------
Shared utilities: metrics, scorers, plotting helpers, bootstrap CI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import bootstrap as scipy_bootstrap
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Scorer callables (compatible with sklearn's scorer protocol)
# ---------------------------------------------------------------------------

def mcc_scorer(est, X, y):
    return matthews_corrcoef(y, est.predict(X))

def balanced_acc_scorer(est, X, y):
    return balanced_accuracy_score(y, est.predict(X))

def f1_scorer(est, X, y):
    return f1_score(y, est.predict(X), zero_division=0)

def recall_scorer(est, X, y):
    return recall_score(y, est.predict(X), zero_division=0)

def specificity_scorer(est, X, y):
    y_pred = est.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

def precision_scorer(est, X, y):
    return precision_score(y, est.predict(X), zero_division=0)

def auc_scorer(est, X, y):
    proba = est.predict_proba(X)[:, 1]
    return roc_auc_score(y, proba)

def prauc_scorer(est, X, y):
    proba = est.predict_proba(X)[:, 1]
    return average_precision_score(y, proba)


ALL_SCORERS = {
    "MCC": mcc_scorer,
    "AUC": auc_scorer,
    "BA": balanced_acc_scorer,
    "F1": f1_scorer,
    "Recall": recall_scorer,
    "Specificity": specificity_scorer,
    "Precision": precision_scorer,
    "PRAUC": prauc_scorer,
}


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def bootstrap_median_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Return (low, high) bootstrap CI for the median."""
    rng = np.random.default_rng(seed)
    medians = [
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return (
        np.percentile(medians, 100 * alpha / 2),
        np.percentile(medians, 100 * (1 - alpha / 2)),
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_metric_comparison(
    results: dict[str, pd.DataFrame],
    metric: str = "MCC",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """
    Box/violin plot comparing a metric across algorithms.

    Parameters
    ----------
    results : dict {algorithm_name: summary_df}
        Each summary_df has a column named `metric`.
    metric : str
    """
    fig, ax = plt.subplots(figsize=figsize)
    data = [df[metric].values for df in results.values()]
    labels = list(results.keys())
    ax.boxplot(data, labels=labels, patch_artist=True)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} across algorithms (rnCV outer folds)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return fig


def plot_feature_frequencies(
    frequencies: pd.Series, top_n: int = 20, figsize: tuple = (8, 5)
) -> plt.Figure:
    """Bar chart of top_n most frequently selected features."""
    freq = frequencies.head(top_n)
    fig, ax = plt.subplots(figsize=figsize)
    freq[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Selection frequency")
    ax.set_title(f"Top {top_n} selected features")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=0.8, label="50% threshold")
    ax.legend()
    plt.tight_layout()
    return fig
