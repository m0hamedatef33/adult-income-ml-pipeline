"""Data loading, cleaning, schema normalization, and splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RAW_NUMERIC_COLS = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

RAW_CATEGORICAL_COLS = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

FEATURE_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS
TARGET_COL = "income"

_COLUMN_ALIASES = {
    "education-num": "education_num",
    "education.num": "education_num",
    "marital-status": "marital_status",
    "marital.status": "marital_status",
    "capital-gain": "capital_gain",
    "capital.gain": "capital_gain",
    "capital-loss": "capital_loss",
    "capital.loss": "capital_loss",
    "hours-per-week": "hours_per_week",
    "hours.per.week": "hours_per_week",
    "native-country": "native_country",
    "native.country": "native_country",
    "class": "income",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names across OpenML, Kaggle, and UCI CSV variants."""
    out = df.copy()
    out.columns = [
        _COLUMN_ALIASES.get(c.strip().lower(), c.strip().lower())
        for c in out.columns
    ]
    return out


def clean_dataset(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean string whitespace, '?' missing markers, types, and duplicates."""
    out = normalize_columns(df)

    missing_features = [c for c in FEATURE_COLS if c not in out.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")

    for col in RAW_CATEGORICAL_COLS:
        s = out[col].astype("string").str.strip()
        s = s.replace({"?": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})
        out[col] = s.astype(object).where(s.notna(), np.nan)

    for col in RAW_NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if TARGET_COL in out.columns:
        target = out[TARGET_COL].astype("string").str.strip().str.rstrip(".")
        out[TARGET_COL] = target.astype(object).where(target.notna(), np.nan)
        out = out.dropna(subset=[TARGET_COL]).copy()

    if drop_duplicates:
        out = out.drop_duplicates().copy()

    out = out.reset_index(drop=True)
    return out


def load_adult_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load Adult Census Income from local CSV or OpenML (version=2)."""
    if csv_path is not None and Path(csv_path).exists():
        raw = pd.read_csv(csv_path)
    else:
        bunch = fetch_openml("adult", version=2, as_frame=True, parser="auto")
        raw = bunch.frame.copy()
    return clean_dataset(raw, drop_duplicates=True)


def split_features_target(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a leak-free stratified train/test split."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataframe.")
    X = df[FEATURE_COLS].copy()
    y = (df[TARGET_COL].astype(str).str.strip().str.rstrip(".") == ">50K").astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
