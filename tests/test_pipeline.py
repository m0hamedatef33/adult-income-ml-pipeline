"""Unit and integration tests for adult_income pipeline (unittest + pytest compatible)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from adult_income.data import FEATURE_COLS, clean_dataset, split_features_target
from adult_income.features import AdultFeatureEngineer, build_preprocessor
from adult_income.predict import predict_records
from adult_income.train import tune_f1_threshold


def _make_synthetic_frame(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 65, size=n),
            "workclass": rng.choice(["Private", "Local-gov", " ?", "Self-emp-not-inc"], size=n),
            "fnlwgt": rng.integers(50000, 350000, size=n),
            "education": rng.choice(["HS-grad", "Bachelors", "Masters", "Some-college"], size=n),
            "education-num": rng.integers(9, 16, size=n),
            "marital-status": rng.choice(["Married-civ-spouse", "Never-married", "Divorced"], size=n),
            "occupation": rng.choice(["Exec-managerial", "Tech-support", "Sales", "?"], size=n),
            "relationship": rng.choice(["Husband", "Wife", "Not-in-family", "Own-child"], size=n),
            "race": rng.choice(["White", "Black", "Asian-Pac-Islander"], size=n),
            "sex": rng.choice(["Male", "Female"], size=n),
            "capital-gain": rng.choice([0, 0, 0, 5000, 15000], size=n),
            "capital-loss": rng.choice([0, 0, 0, 1800], size=n),
            "hours-per-week": rng.integers(20, 65, size=n),
            "native-country": rng.choice(["United-States", "Mexico", "?"], size=n),
            "class": rng.choice([" <=50K", " >50K."], size=n, p=[0.7, 0.3]),
        }
    )


class TestAdultIncomePipeline(unittest.TestCase):
    def test_clean_dataset_normalizes_and_handles_question_marks(self) -> None:
        raw = _make_synthetic_frame(40)
        dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        cleaned = clean_dataset(dup, drop_duplicates=True)

        self.assertEqual(len(cleaned), 40)
        for col in FEATURE_COLS:
            self.assertIn(col, cleaned.columns)
        self.assertIn("income", cleaned.columns)
        self.assertTrue(set(cleaned["income"].unique()).issubset({"<=50K", ">50K"}))
        self.assertFalse((cleaned["occupation"].dropna() == "?").any())

    def test_feature_engineer_creates_expected_columns(self) -> None:
        cleaned = clean_dataset(_make_synthetic_frame(20))
        eng = AdultFeatureEngineer().fit_transform(cleaned[FEATURE_COLS])
        for col in ("capital_net", "has_capital_activity", "hours_per_week_clipped", "is_full_time_plus"):
            self.assertIn(col, eng.columns)
        self.assertTrue((eng["hours_per_week_clipped"] <= 80.0).all())
        self.assertTrue((eng["hours_per_week_clipped"] >= 1.0).all())

    def test_pipeline_handles_unseen_categories_and_nans_and_predicts(self) -> None:
        cleaned = clean_dataset(_make_synthetic_frame(80))
        X_train, X_test, y_train, _ = split_features_target(cleaned, test_size=0.25, random_state=7)

        pipe = Pipeline(
            [
                ("preprocess", build_preprocessor(use_feature_engineering=True)),
                ("model", LogisticRegression(max_iter=500)),
            ]
        )
        pipe.fit(X_train, y_train)

        unseen_record = X_test.iloc[0].to_dict()
        unseen_record["occupation"] = "Brand-New-Role"
        unseen_record["native_country"] = None
        unseen_record["workclass"] = "?"

        artifact = {"model": pipe, "threshold": 0.45}
        preds = predict_records([unseen_record], artifact)
        self.assertEqual(len(preds), 1)
        self.assertGreaterEqual(preds[0]["probability_gt_50k"], 0.0)
        self.assertLessEqual(preds[0]["probability_gt_50k"], 1.0)
        self.assertIn(preds[0]["prediction"], {"<=50K", ">50K"})

    def test_tune_f1_threshold_returns_valid_range(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.25, 0.35, 0.42, 0.65, 0.8, 0.92])
        t, best_f1 = tune_f1_threshold(y_true, y_proba)
        self.assertGreaterEqual(t, 0.15)
        self.assertLessEqual(t, 0.85)
        self.assertAlmostEqual(best_f1, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
