"""
preprocessing.py
----------------
Preprocessing pipeline for MLCB Assignment 2.
Builds a full sklearn Pipeline ready to accept raw input.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Return a ColumnTransformer that:
    - Imputes + scales numerical features
    - Imputes + one-hot encodes categorical features

    Parameters
    ----------
    numerical_features : list of str
    categorical_features : list of str

    Returns
    -------
    sklearn ColumnTransformer
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


def build_full_pipeline(estimator, preprocessor) -> Pipeline:
    """
    Combine preprocessor + estimator into a single Pipeline.
    This is the object to save as final_model.pkl.
    """
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])
