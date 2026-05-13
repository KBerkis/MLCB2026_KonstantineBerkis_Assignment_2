import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score, matthews_corrcoef, balanced_accuracy_score,
    f1_score, recall_score, precision_score,
    average_precision_score, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import KNNImputer

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ──────────────────────────────────────────────────────────────────────────────
# Column definitions
# ──────────────────────────────────────────────────────────────────────────────

# Unordered categoricals → One-Hot Encoded
OHE_COLS = ["cp", "restecg", "thal"]

# Continuous + ordinal features → StandardScaler
# ca (0-3) and slope (0-2) are ordinal; scaling is required for LR/LDA
# and harmless for tree-based models — justified in report.
CONTINUOUS_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope"]

# Binary features → passed through as-is (already 0/1)
PASSTHROUGH_COLS = ["sex", "fbs", "exang"]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _extract_imputer_k(params):
    """Return n_neighbors from a params dict without mutating it."""
    return params.get("imputer__n_neighbors", 5)

def _classifier_params(params):
    """
    Return a dict of classifier-only params, stripped of the
    'classifier__' prefix.
    Uses startswith check — safe if other pipeline params are added later
    (e.g. preprocessor__ keys won't be silently included).
    Does not mutate the input dict.
    """
    return {
        k.replace("classifier__", ""): v
        for k, v in params.items()
        if k.startswith("classifier__")
    }


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline builder
# ──────────────────────────────────────────────────────────────────────────────

def build_pipeline(estimator, n_neighbors=5):
    """
    Constructs a full sklearn Pipeline:
        1. KNNImputer        — handles NaNs; operates on raw numerics
                               BEFORE encoding/scaling to avoid leakage
        2. ColumnTransformer — OHE for unordered categoricals,
                               StandardScaler for continuous + ordinal,
                               passthrough for binary
        3. Classifier

    Parameters
    ----------
    estimator    : unfitted sklearn-compatible classifier
    n_neighbors  : KNNImputer neighbours (tunable, odd values 3-9)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ohe",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                OHE_COLS,
            ),
            (
                "scaler",
                StandardScaler(),
                CONTINUOUS_COLS,
            ),
            (
                "passthrough",
                "passthrough",
                PASSTHROUGH_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("imputer",      KNNImputer(n_neighbors=n_neighbors)),
            ("preprocessor", preprocessor),
            ("classifier",   estimator),
        ]
    )


# ──────────────────────────────────────────────────────────────────────────────
# Hyperparameter suggestion
# ──────────────────────────────────────────────────────────────────────────────

def suggest_params(trial, estimator):
    """
    Returns a flat dict of hyperparameters sampled by the Optuna trial.

    Keys follow the pattern:
      - "imputer__n_neighbors"  → extracted by _extract_imputer_k()
      - "classifier__<param>"   → stripped by _classifier_params()

    imputer__n_neighbors uses step=2 to keep values odd (3,5,7,9),
    avoiding ties in KNN voting.
    """
    name = type(estimator).__name__

    # Imputer param — shared across all classifiers
    params = {
        "imputer__n_neighbors": trial.suggest_int(
            "imputer__n_neighbors", 3, 9, step=2
        ),
    }

    if name == "LogisticRegression":
        params.update({
            "classifier__C":        trial.suggest_float("C", 1e-3, 10.0, log=True),
            "classifier__l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
            # penalty fixed to elasticnet; solver must be saga
        })

    elif name == "RandomForestClassifier":
        params.update({
            "classifier__n_estimators":      trial.suggest_int("n_estimators", 100, 500, step=50),
            "classifier__max_depth":         trial.suggest_int("max_depth", 3, 15),
            "classifier__min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "classifier__max_features":      trial.suggest_float("max_features", 0.3, 1.0),
            # tunable imbalance correction — lets the data decide
            "classifier__class_weight":      trial.suggest_categorical(
                "class_weight", ["balanced", None]
            ),
        })

    elif name == "LGBMClassifier":
        params.update({
            "classifier__n_estimators":  trial.suggest_int("n_estimators", 100, 500, step=50),
            "classifier__max_depth":     trial.suggest_int("max_depth", 3, 10),
            "classifier__learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "classifier__num_leaves":    trial.suggest_int("num_leaves", 15, 63),
            "classifier__reg_alpha":     trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "classifier__reg_lambda":    trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            # tunable imbalance correction
            "classifier__class_weight":  trial.suggest_categorical(
                "class_weight", ["balanced", None]
            ),
        })

    elif name == "XGBClassifier":
        params.update({
            "classifier__n_estimators":     trial.suggest_int("n_estimators", 100, 500, step=50),
            "classifier__max_depth":        trial.suggest_int("max_depth", 3, 10),
            "classifier__learning_rate":    trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "classifier__subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "classifier__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            # XGBoost uses scale_pos_weight instead of class_weight
            "classifier__scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 3.0),
        })

    elif name == "CatBoostClassifier":
        params.update({
            "classifier__iterations":    trial.suggest_int("iterations", 100, 500, step=50),
            "classifier__depth":         trial.suggest_int("depth", 3, 10),
            "classifier__learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "classifier__l2_leaf_reg":        trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
            # CatBoost-specific imbalance correction — note capital "B" in "Balanced"
            "classifier__auto_class_weights": trial.suggest_categorical(
                "auto_class_weights", ["Balanced", "None"]
            ),
        })

    elif name == "LinearDiscriminantAnalysis":
        params.update({
            "classifier__shrinkage": trial.suggest_float("shrinkage", 0.0, 1.0),
            # solver enforced here — default svd does not support shrinkage
            # and would crash at runtime if not overridden
            "classifier__solver":    "lsqr",
        })

    elif name == "GaussianNB":
        params.update({
            "classifier__var_smoothing": trial.suggest_float(
                "var_smoothing", 1e-10, 1e-6, log=True
            ),
        })

    return params


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class RepeatedNestedCV:
    """
    Repeated Nested Cross-Validation pipeline for binary classification.

    Parameters
    ----------
    estimators   : list of tuples — [(name, unfitted_classifier), ...]
    param_spaces : callable(trial, estimator) → dict of hyperparameters
                   sampled by the Optuna trial.  Defaults to the module-level
                   suggest_params function.  Pass a custom callable to override
                   the hyperparameter search space without subclassing.
    n_repeats    : number of repetitions R (default 10)
    n_outer      : outer folds N (default 5)
    n_inner      : inner folds K (default 3)
    n_trials     : Optuna trials per inner loop (default 50)
    seed         : base random seed for reproducibility
    tune         : True  → 3b full rnCV with Optuna inner loop
                   False → 3a baseline, default hyperparams, no inner loop
    """

    def __init__(
        self,
        estimators,
        param_spaces=None,
        n_repeats=10,
        n_outer=5,
        n_inner=3,
        n_trials=50,
        seed=42,
        tune=True,
    ):
        self.estimators   = estimators
        self.param_spaces = param_spaces if param_spaces is not None else suggest_params
        self.n_repeats    = n_repeats
        self.n_outer      = n_outer
        self.n_inner      = n_inner
        self.n_trials     = n_trials
        self.seed         = seed
        self.tune         = tune

        # Populated after fit()
        self.results_ = {}
        self.summary_ = {}

    # ──────────────────────────────────────────────────────────────────
    # PUBLIC
    # ──────────────────────────────────────────────────────────────────

    def fit(self, X, y):
        """Runs rnCV for all estimators. Populates results_ and summary_."""
        for name, estimator in self.estimators:
            print(f"\n{'='*55}")
            print(f"  {name}  (tune={'ON' if self.tune else 'OFF — baseline'})")
            print(f"{'='*55}")

            all_fold_scores = []

            for r in range(self.n_repeats):
                print(f"\n  Repetition {r+1}/{self.n_repeats}")
                # unique seed per rep — deterministic but produces distinct folds
                rep_seed = self.seed + r * 100
                rep_results = self._run_outer_loop(X, y, estimator, rep_seed)
                all_fold_scores.extend(rep_results)

            # 50 rows per estimator (n_outer × n_repeats)
            df = pd.DataFrame(all_fold_scores)
            df["estimator"] = name
            self.results_[name] = df
            self.summary_[name] = self._summarise(df)

        return self

    def compare(self):
        """
        Returns a summary DataFrame of median metrics + 95% CIs
        across all 50 evaluation points, one row per estimator.
        """
        rows = []
        for name, summary in self.summary_.items():
            row = {"estimator": name}
            row.update(summary)
            rows.append(row)
        return pd.DataFrame(rows).set_index("estimator")

    def get_results(self, estimator_name=None):
        """
        Returns per-fold scores DataFrame.
        Pass an estimator name to filter, or omit for all estimators combined.
        """
        if estimator_name:
            return self.results_[estimator_name]
        return pd.concat(self.results_.values(), ignore_index=True)

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Outer loop
    # ──────────────────────────────────────────────────────────────────

    def _run_outer_loop(self, X, y, estimator, seed):
        """
        One repetition of nested CV.
        Returns a list of metric dicts, one per outer fold.

        tune=True  → inner loop runs, hyperparams optimised per fold
        tune=False → inner loop skipped, classifier defaults used
        """
        outer_cv = StratifiedKFold(
            n_splits=self.n_outer, shuffle=True, random_state=seed
        )
        fold_scores = []

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):

            X_outer_train = X.iloc[train_idx].reset_index(drop=True)
            X_outer_test  = X.iloc[test_idx].reset_index(drop=True)
            y_outer_train = y.iloc[train_idx].reset_index(drop=True)
            y_outer_test  = y.iloc[test_idx].reset_index(drop=True)

            if self.tune:
                # 3b — Optuna tunes classifier + imputer jointly
                best_params    = self._run_inner_loop(
                    X_outer_train, y_outer_train,
                    estimator, seed=seed + fold_idx,
                )
                # safe extraction — does not mutate best_params
                n_neighbors    = _extract_imputer_k(best_params)
                clf_params     = _classifier_params(best_params)
                fold_estimator = clone(estimator)
                fold_estimator.set_params(**clf_params)
            else:
                # 3a — no tuning, fixed defaults
                best_params    = {}
                n_neighbors    = 5
                fold_estimator = clone(estimator)

            pipeline = build_pipeline(fold_estimator, n_neighbors=n_neighbors)
            pipeline.fit(X_outer_train, y_outer_train)

            scores = self._evaluate(pipeline, X_outer_test, y_outer_test)
            scores["fold"]             = fold_idx + 1
            scores["best_n_neighbors"] = n_neighbors
            scores["best_params"]      = str(best_params)
            fold_scores.append(scores)

            print(
                f"    Fold {fold_idx+1}/{self.n_outer} — "
                f"AUC: {scores['auc']:.3f} | "
                f"MCC: {scores['mcc']:.3f} | "
                f"BA:  {scores['bal_acc']:.3f} | "
                f"KNN-k: {n_neighbors}"
            )

        return fold_scores

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Inner loop
    # ──────────────────────────────────────────────────────────────────

    def _run_inner_loop(self, X_outer_train, y_outer_train, estimator, seed):
        """
        Optuna study over inner folds.
        Tunes classifier hyperparameters AND imputer n_neighbors jointly.
        Returns study.best_params — a fresh dict, not mutated anywhere.
        Only called when tune=True.
        """
        inner_cv = StratifiedKFold(
            n_splits=self.n_inner, shuffle=True, random_state=seed
        )

        def objective(trial):
            params = self.param_spaces(trial, estimator)

            # safe extraction — get, not pop; params dict stays intact
            n_neighbors    = _extract_imputer_k(params)
            clf_params     = _classifier_params(params)

            inner_scores = []

            for inner_train_idx, val_idx in inner_cv.split(
                X_outer_train, y_outer_train
            ):
                X_inner_train = X_outer_train.iloc[inner_train_idx].reset_index(drop=True)
                X_val         = X_outer_train.iloc[val_idx].reset_index(drop=True)
                y_inner_train = y_outer_train.iloc[inner_train_idx].reset_index(drop=True)
                y_val         = y_outer_train.iloc[val_idx].reset_index(drop=True)

                inner_estimator = clone(estimator)
                inner_estimator.set_params(**clf_params)
                pipeline = build_pipeline(inner_estimator, n_neighbors=n_neighbors)
                pipeline.fit(X_inner_train, y_inner_train)

                y_proba = pipeline.predict_proba(X_val)[:, 1]
                inner_scores.append(roc_auc_score(y_val, y_proba))

            return np.mean(inner_scores)

        sampler = optuna.samplers.TPESampler(seed=seed)
        study   = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        return study.best_params   # fresh dict from Optuna, never mutated

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Evaluate
    # ──────────────────────────────────────────────────────────────────

    def _evaluate(self, pipeline, X_test, y_test):
        """Computes all required metrics on a fitted pipeline."""
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        return {
            "auc":         roc_auc_score(y_test, y_proba),
            "mcc":         matthews_corrcoef(y_test, y_pred),
            "bal_acc":     balanced_accuracy_score(y_test, y_pred),
            "f1":          f1_score(y_test, y_pred, zero_division=0),
            "recall":      recall_score(y_test, y_pred, zero_division=0),
            "precision":   precision_score(y_test, y_pred, zero_division=0),
            "specificity": specificity,
            "prauc":       average_precision_score(y_test, y_proba),
        }

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Summarise
    # ──────────────────────────────────────────────────────────────────

    def _summarise(self, df, ci=0.95, n_bootstrap=2000):
        """
        Computes median + bootstrapped CI for each metric.
        Returns a flat dict: {metric, metric_ci_lo, metric_ci_hi}
        """
        metrics = ["auc", "mcc", "bal_acc", "f1",
                   "recall", "precision", "specificity", "prauc"]
        summary = {}
        rng = np.random.default_rng(self.seed)

        for metric in metrics:
            values = df[metric].values
            median = np.median(values)

            boot_medians = [
                np.median(rng.choice(values, size=len(values), replace=True))
                for _ in range(n_bootstrap)
            ]
            lo = np.percentile(boot_medians, (1 - ci) / 2 * 100)
            hi = np.percentile(boot_medians, (1 + ci) / 2 * 100)

            summary[metric]            = round(median, 4)
            summary[f"{metric}_ci_lo"] = round(lo, 4)
            summary[f"{metric}_ci_hi"] = round(hi, 4)

        return summary