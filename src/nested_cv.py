"""
nested_cv.py
------------
Repeated Nested Cross-Validation (rnCV) class for MLCB Assignment 2.

Outer loop : N-fold CV × R repetitions  (default: N=5, R=10)
Inner loop : K-fold CV with Optuna hyperparameter tuning (default: K=3, n_trials=50)
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


class NestedCV:
    """
    Repeated Nested Cross-Validation with optional Optuna hyperparameter tuning
    and optional feature selection on the outer loop.

    Parameters
    ----------
    estimator : sklearn estimator or Pipeline
        The classifier to evaluate. Must implement fit/predict.
    param_space_fn : callable, optional
        Function(trial) -> dict of hyperparameters for Optuna.
        If None, inner-loop tuning is disabled (default HP baseline).
    n_outer : int
        Number of outer CV folds (N). Default 5.
    n_inner : int
        Number of inner CV folds (K). Default 3.
    n_repeats : int
        Number of outer CV repetitions (R). Default 10.
    n_trials : int
        Number of Optuna trials per outer fold. Default 50.
    inner_scoring : str or callable
        Metric for inner-loop model selection. Default 'roc_auc'.
    outer_metrics : dict
        {metric_name: scorer} computed on each outer test fold.
    feature_selector : callable, optional
        Function(X_train, y_train) -> selected_feature_indices.
        Applied inside each outer fold to avoid data leakage.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        param_space_fn: Optional[Callable] = None,
        n_outer: int = 5,
        n_inner: int = 3,
        n_repeats: int = 10,
        n_trials: int = 50,
        inner_scoring: str = "roc_auc",
        outer_metrics: Optional[Dict[str, Any]] = None,
        feature_selector: Optional[Callable] = None,
        random_state: int = 42,
    ):
        self.estimator = estimator
        self.param_space_fn = param_space_fn
        self.n_outer = n_outer
        self.n_inner = n_inner
        self.n_repeats = n_repeats
        self.n_trials = n_trials
        self.inner_scoring = inner_scoring
        self.outer_metrics = outer_metrics or {}
        self.feature_selector = feature_selector
        self.random_state = random_state

        # Results populated after fit()
        self.results_: List[Dict] = []
        self.feature_selection_counts_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NestedCV":
        """Run rnCV and store per-fold results in self.results_."""
        X = np.asarray(X)
        y = np.asarray(y)
        n_features = X.shape[1]

        if self.feature_selector is not None:
            self.feature_selection_counts_ = np.zeros(n_features, dtype=int)

        self.results_ = []

        for rep in range(self.n_repeats):
            seed = self.random_state + rep
            outer_cv = StratifiedKFold(
                n_splits=self.n_outer, shuffle=True, random_state=seed
            )

            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                # --- Optional feature selection (outer loop only) ---
                selected = None
                if self.feature_selector is not None:
                    selected = self.feature_selector(X_train, y_train)
                    self.feature_selection_counts_[selected] += 1
                    X_train = X_train[:, selected]
                    X_test = X_test[:, selected]

                # --- Inner loop: hyperparameter tuning or default ---
                if self.param_space_fn is not None:
                    best_params = self._tune_inner(
                        X_train, y_train, seed=seed + fold * 1000
                    )
                    est = clone(self.estimator)
                    est.set_params(**best_params)
                else:
                    est = clone(self.estimator)
                    best_params = {}

                # --- Fit on full outer training fold ---
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(X_train, y_train)

                # --- Evaluate on outer test fold ---
                fold_result = {
                    "repetition": rep,
                    "fold": fold,
                    "best_params": best_params,
                    "selected_features": selected,
                }
                for metric_name, scorer in self.outer_metrics.items():
                    fold_result[metric_name] = scorer(est, X_test, y_test)

                self.results_.append(fold_result)

        return self

    def summary(self) -> pd.DataFrame:
        """Return a DataFrame of per-fold metric results."""
        return pd.DataFrame(self.results_)

    def metric_stats(self) -> pd.DataFrame:
        """Return median and 95% bootstrap CI for each metric."""
        df = self.summary()
        metric_cols = list(self.outer_metrics.keys())
        rows = []
        for col in metric_cols:
            values = df[col].values
            median = np.median(values)
            ci_low, ci_high = self._bootstrap_ci(values)
            rows.append(
                {
                    "metric": col,
                    "median": median,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "mean": np.mean(values),
                    "std": np.std(values),
                }
            )
        return pd.DataFrame(rows).set_index("metric")

    def feature_selection_frequencies(
        self, feature_names: Optional[List[str]] = None
    ) -> pd.Series:
        """Return selection frequency (0–1) per feature across all outer folds."""
        if self.feature_selection_counts_ is None:
            raise ValueError("Run fit() with a feature_selector first.")
        total_folds = self.n_outer * self.n_repeats
        freq = self.feature_selection_counts_ / total_folds
        index = feature_names if feature_names is not None else range(len(freq))
        return pd.Series(freq, index=index, name="selection_frequency").sort_values(
            ascending=False
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _tune_inner(
        self, X_train: np.ndarray, y_train: np.ndarray, seed: int
    ) -> Dict:
        """Run Optuna inner-loop tuning and return best hyperparameters."""
        inner_cv = StratifiedKFold(
            n_splits=self.n_inner, shuffle=True, random_state=seed
        )

        def objective(trial):
            params = self.param_space_fn(trial)
            est = clone(self.estimator)
            est.set_params(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(
                    est,
                    X_train,
                    y_train,
                    cv=inner_cv,
                    scoring=self.inner_scoring,
                    error_score=0.0,
                )
            return scores.mean()

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        return study.best_params

    @staticmethod
    def _bootstrap_ci(
        values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
    ) -> Tuple[float, float]:
        """Bootstrap 95% CI for the median."""
        rng = np.random.default_rng(seed)
        boot_medians = [
            np.median(rng.choice(values, size=len(values), replace=True))
            for _ in range(n_boot)
        ]
        lo = np.percentile(boot_medians, 100 * alpha / 2)
        hi = np.percentile(boot_medians, 100 * (1 - alpha / 2))
        return lo, hi
