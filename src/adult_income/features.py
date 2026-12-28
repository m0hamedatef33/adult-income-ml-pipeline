"""Feature engineering and leak-free scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS

ENGINEERED_NUMERIC_COLS = [
    "capital_net",
    "has_capital_activity",
    "hours_per_week_clipped",
    "is_full_time_plus",
]


class AdultFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-grounded, stateless tabular feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        cap_gain = pd.to_numeric(out["capital_gain"], errors="coerce").fillna(0.0)
        cap_loss = pd.to_numeric(out["capital_loss"], errors="coerce").fillna(0.0)
        hours = pd.to_numeric(out["hours_per_week"], errors="coerce").fillna(40.0)

        out["capital_net"] = cap_gain - cap_loss
        out["has_capital_activity"] = ((cap_gain > 0) | (cap_loss > 0)).astype(float)
        out["hours_per_week_clipped"] = np.clip(hours, 1.0, 80.0)
        out["is_full_time_plus"] = (hours >= 45.0).astype(float)
        return out


def build_preprocessor(use_feature_engineering: bool = True) -> Pipeline | ColumnTransformer:
    """Build preprocessing pipeline supporting unseen categories and missing values."""
    num_cols = list(RAW_NUMERIC_COLS)
    if use_feature_engineering:
        num_cols = num_cols + ENGINEERED_NUMERIC_COLS

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, num_cols),
            ("categorical", categorical_pipe, list(RAW_CATEGORICAL_COLS)),
        ],
        remainder="drop",
    )

    if use_feature_engineering:
        return Pipeline(
            steps=[
                ("engineer", AdultFeatureEngineer()),
                ("columns", transformer),
            ]
        )
    return transformer
