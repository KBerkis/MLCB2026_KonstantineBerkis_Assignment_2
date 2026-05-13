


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
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectFromModel
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── re-export originals so notebooks can import everything from one place ──
from rncv import (
    OHE_COLS, CONTINUOUS_COLS, PASSTHROUGH_COLS,
    build_pipeline, suggest_params,
    _extract_imputer_k, _classifier_params,
)


# ──────────────────────────────────────────────────────────────────────────────
# Feature-name helper
# ──────────────────────────────────────────────────────────────────────────────

def get_feature_names_after_preprocessing(pipeline):
    """
    Returns the ordered list of feature names AFTER the ColumnTransformer
    step, so that permutation importance results can be mapped back to them.
    Works with the standard pipeline structure in build_pipeline().
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


# ──────────────────────────────────────────────────────────────────────────────
# Feature selection inside one outer training fold
# ──────────────────────────────────────────────────────────────────────────────

def _select_features_permutation(
    X_train_raw, y_train,
    n_neighbors=5,
    fs_top_k=None,
    fs_threshold=0.80,
    seed=42,
):
    """
    Fits a lightweight LGBM surrogate on the preprocessed training fold,
    ranks features by mean permutation importance (5 repeats), then selects
    either the top-k or enough features to explain fs_threshold of total
    importance.

    Returns
    -------
    selected_features : list[str]  — feature names after preprocessing
    importance_series : pd.Series  — importance per feature (sorted desc)
    """
    # Build a surrogate pipeline (LGBM — fast, works well as importance proxy)
    surrogate = LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        class_weight="balanced", random_state=seed, verbose=-1,
    )
    pipe = build_pipeline(surrogate, n_neighbors=n_neighbors)
    pipe.fit(X_train_raw, y_train)

    feature_names = get_feature_names_after_preprocessing(pipe)

    # Transform training data first, then run permutation on classifier only
    X_transformed = pipe[:-1].transform(X_train_raw)   # preprocessor output (18 cols)
    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)
    
    perm = permutation_importance(
        pipe.named_steps['classifier'], X_transformed_df, y_train,
        n_repeats=5, scoring='roc_auc',
        random_state=seed, n_jobs=-1,
    )
    importances = perm.importances_mean
    importances = np.clip(importances, 0, None)
    
    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    if fs_top_k is not None:
        selected = list(imp_series.head(fs_top_k).index)
    else:
        cum = imp_series.cumsum() / imp_series.sum()
        selected = list(imp_series[cum <= fs_threshold].index)
        # always keep at least 2 features
        if len(selected) < 2:
            selected = list(imp_series.head(2).index)

    return selected, imp_series


def _select_features_sfm(
    X_train_raw, y_train,
    estimator,
    n_neighbors=5,
    fs_top_k=None,
    fs_threshold=0.80,
    seed=42,
):
    """
    SelectFromModel using the winner estimator's own feature_importances_.
    Only appropriate for tree-based models.
    """
    pipe = build_pipeline(clone(estimator), n_neighbors=n_neighbors)
    pipe.fit(X_train_raw, y_train)

    feature_names = get_feature_names_after_preprocessing(pipe)
    importances = pipe.named_steps["classifier"].feature_importances_
    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    if fs_top_k is not None:
        selected = list(imp_series.head(fs_top_k).index)
    else:
        cum = imp_series.cumsum() / imp_series.sum()
        selected = list(imp_series[cum <= fs_threshold].index)
        if len(selected) < 2:
            selected = list(imp_series.head(2).index)

    return selected, imp_series


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class RepeatedNestedCVwithFS:
    """
    Repeated Nested Cross-Validation with model-agnostic Feature Selection.

    Identical to RepeatedNestedCV but adds an FS step at the START of
    each outer training fold (before the inner loop / pipeline fit).

    Extra parameters
    ----------------
    fs_method    : "permutation" (default) | "sfm"
                   permutation → LGBM surrogate, model-agnostic
                   sfm         → SelectFromModel with winner's importances_
    fs_top_k     : int | None — keep exactly top-k features.
                   If None, fs_threshold controls how many are kept.
    fs_threshold : float (0–1) — cumulative importance fraction to retain
                   (only used when fs_top_k is None).  Default 0.80.

    After fit()
    -----------
    feature_freq_   : pd.Series — selection frequency (0–1) per post-preprocessing
                      feature name, across all folds × repetitions.
    raw_selections_ : list[list[str]] — selected feature names per fold.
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
        fs_method="permutation",
        fs_top_k=None,
        fs_threshold=0.80,
    ):
        self.estimators    = estimators
        self.param_spaces  = param_spaces if param_spaces is not None else suggest_params
        self.n_repeats     = n_repeats
        self.n_outer       = n_outer
        self.n_inner       = n_inner
        self.n_trials      = n_trials
        self.seed          = seed
        self.tune          = tune
        self.fs_method     = fs_method
        self.fs_top_k      = fs_top_k
        self.fs_threshold  = fs_threshold

        self.results_         = {}
        self.summary_         = {}
        self.feature_freq_    = {}   # per estimator
        self.raw_selections_  = {}   # per estimator

    # ──────────────────────────────────────────────────────────────────
    # PUBLIC
    # ──────────────────────────────────────────────────────────────────

    def fit(self, X, y):
        """Runs rnCV+FS for all estimators."""
        for name, estimator in self.estimators:
            print(f"\n{'='*60}")
            print(f"  {name}  (tune={'ON' if self.tune else 'OFF'} | FS={self.fs_method})")
            print(f"{'='*60}")

            all_fold_scores = []
            all_selections  = []

            for r in range(self.n_repeats):
                print(f"\n  Repetition {r+1}/{self.n_repeats}")
                rep_seed = self.seed + r * 100
                fold_scores, fold_selections = self._run_outer_loop(
                    X, y, estimator, rep_seed
                )
                all_fold_scores.extend(fold_scores)
                all_selections.extend(fold_selections)

            df = pd.DataFrame(all_fold_scores)
            df["estimator"] = name
            self.results_[name]        = df
            self.summary_[name]        = self._summarise(df)
            self.raw_selections_[name] = all_selections

            # Feature frequency: fraction of folds in which each feature was selected
            all_feats = sorted(set(f for sel in all_selections for f in sel))
            freq = {f: sum(f in sel for sel in all_selections) / len(all_selections)
                    for f in all_feats}
            self.feature_freq_[name] = pd.Series(freq).sort_values(ascending=False)

        return self

    def compare(self):
        rows = []
        for name, summary in self.summary_.items():
            row = {"estimator": name}
            row.update(summary)
            rows.append(row)
        return pd.DataFrame(rows).set_index("estimator")

    def get_results(self, estimator_name=None):
        if estimator_name:
            return self.results_[estimator_name]
        return pd.concat(self.results_.values(), ignore_index=True)

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Outer loop (with FS injected)
    # ──────────────────────────────────────────────────────────────────

    def _run_outer_loop(self, X, y, estimator, seed):
        outer_cv = StratifiedKFold(
            n_splits=self.n_outer, shuffle=True, random_state=seed
        )
        fold_scores     = []
        fold_selections = []

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
            X_outer_train = X.iloc[train_idx].reset_index(drop=True)
            X_outer_test  = X.iloc[test_idx].reset_index(drop=True)
            y_outer_train = y.iloc[train_idx].reset_index(drop=True)
            y_outer_test  = y.iloc[test_idx].reset_index(drop=True)

            # ── STEP 1: Feature selection on outer TRAIN fold only ──────
            fs_seed = seed + fold_idx * 7

            if self.fs_method == "sfm":
                selected_features, imp_series = _select_features_sfm(
                    X_outer_train, y_outer_train,
                    estimator=estimator,
                    n_neighbors=5,
                    fs_top_k=self.fs_top_k,
                    fs_threshold=self.fs_threshold,
                    seed=fs_seed,
                )
            else:  # permutation (default)
                selected_features, imp_series = _select_features_permutation(
                    X_outer_train, y_outer_train,
                    n_neighbors=5,
                    fs_top_k=self.fs_top_k,
                    fs_threshold=self.fs_threshold,
                    seed=fs_seed,
                )

            fold_selections.append(selected_features)

            # ── STEP 2: Build a feature-filtered pipeline ───────────────
            # We need the raw column names that correspond to the selected
            # post-preprocessing feature names. We do this by:
            #   a) fitting a temporary pipeline to get feature mapping
            #   b) passing only the raw columns that produce those features
            # Since OHE expands columns, we map back to original raw cols.
            raw_cols_to_keep = self._map_features_to_raw_cols(selected_features)

            X_train_fs = X_outer_train[raw_cols_to_keep]
            X_test_fs  = X_outer_test[raw_cols_to_keep]

            # Rebuild column definitions for the reduced set
            ohe_cols_fs   = [c for c in OHE_COLS  if c in raw_cols_to_keep]
            cont_cols_fs  = [c for c in CONTINUOUS_COLS if c in raw_cols_to_keep]
            pass_cols_fs  = [c for c in PASSTHROUGH_COLS if c in raw_cols_to_keep]

            # ── STEP 3: Tune / train on the feature-selected data ───────
            if self.tune:
                best_params    = self._run_inner_loop(
                    X_train_fs, y_outer_train,
                    estimator,
                    ohe_cols_fs, cont_cols_fs, pass_cols_fs,
                    seed=seed + fold_idx,
                )
                n_neighbors    = _extract_imputer_k(best_params)
                clf_params     = _classifier_params(best_params)
                fold_estimator = clone(estimator)
                fold_estimator.set_params(**clf_params)
            else:
                best_params    = {}
                n_neighbors    = 5
                fold_estimator = clone(estimator)

            pipeline = self._build_fs_pipeline(
                fold_estimator, n_neighbors,
                ohe_cols_fs, cont_cols_fs, pass_cols_fs,
            )
            pipeline.fit(X_train_fs, y_outer_train)

            scores = self._evaluate(pipeline, X_test_fs, y_outer_test)
            scores["fold"]             = fold_idx + 1
            scores["n_features"]       = len(selected_features)
            scores["best_n_neighbors"] = n_neighbors
            scores["best_params"]      = str(best_params)
            fold_scores.append(scores)

            print(
                f"    Fold {fold_idx+1}/{self.n_outer} — "
                f"AUC: {scores['auc']:.3f} | MCC: {scores['mcc']:.3f} | "
                f"BA: {scores['bal_acc']:.3f} | n_features: {len(selected_features)}"
            )

        return fold_scores, fold_selections

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Inner loop (FS-aware)
    # ──────────────────────────────────────────────────────────────────

    def _run_inner_loop(
        self, X_outer_train, y_outer_train, estimator,
        ohe_cols, cont_cols, pass_cols, seed,
    ):
        inner_cv = StratifiedKFold(
            n_splits=self.n_inner, shuffle=True, random_state=seed
        )

        def objective(trial):
            params      = self.param_spaces(trial, estimator)
            n_neighbors = _extract_imputer_k(params)
            clf_params  = _classifier_params(params)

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
                pipeline = self._build_fs_pipeline(
                    inner_estimator, n_neighbors, ohe_cols, cont_cols, pass_cols
                )
                pipeline.fit(X_inner_train, y_inner_train)
                y_proba = pipeline.predict_proba(X_val)[:, 1]
                inner_scores.append(roc_auc_score(y_val, y_proba))

            return np.mean(inner_scores)

        sampler = optuna.samplers.TPESampler(seed=seed)
        study   = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        return study.best_params

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Build pipeline for a feature-selected subset
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_fs_pipeline(estimator, n_neighbors, ohe_cols, cont_cols, pass_cols):
        transformers = []
        if ohe_cols:
            transformers.append((
                "ohe",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                ohe_cols,
            ))
        if cont_cols:
            transformers.append(("scaler", StandardScaler(), cont_cols))
        if pass_cols:
            transformers.append(("passthrough", "passthrough", pass_cols))

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        return Pipeline(steps=[
            ("imputer",      KNNImputer(n_neighbors=n_neighbors)),
            ("preprocessor", preprocessor),
            ("classifier",   estimator),
        ])

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Map post-preprocessing feature names → raw column names
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _map_features_to_raw_cols(selected_features):
        """
        Given a list of post-preprocessing feature names (which may include
        OHE-expanded names like 'cp_1', 'cp_2'), map back to the original
        raw DataFrame column names needed to reproduce them.
        """
        raw_needed = set()
        for feat in selected_features:
            # OHE cols: feat name starts with the raw column name
            matched = False
            for col in OHE_COLS:
                if feat == col or feat.startswith(col + "_"):
                    raw_needed.add(col)
                    matched = True
                    break
            if not matched:
                # continuous or passthrough — feature name IS the raw col name
                raw_needed.add(feat)
        return list(raw_needed)

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE — Evaluate
    # ──────────────────────────────────────────────────────────────────

    def _evaluate(self, pipeline, X_test, y_test):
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
