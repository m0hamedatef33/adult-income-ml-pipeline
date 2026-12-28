"""CLI prediction utility for the trained Adult Census Income pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .data import FEATURE_COLS, clean_dataset


def load_artifact(model_path: str | Path = "models/model.joblib") -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run 'python -m adult_income.train' first."
        )
    return joblib.load(path)


def predict_records(
    records: list[dict[str, Any]],
    artifact: dict[str, Any],
    threshold_override: float | None = None,
) -> list[dict[str, Any]]:
    df = pd.DataFrame(records)
    cleaned = clean_dataset(df, drop_duplicates=False)
    X = cleaned[FEATURE_COLS]
    proba = artifact["model"].predict_proba(X)[:, 1]
    threshold = float(threshold_override if threshold_override is not None else artifact["threshold"])

    results: list[dict[str, Any]] = []
    for p in proba:
        pred_int = int(p >= threshold)
        results.append(
            {
                "probability_gt_50k": round(float(p), 4),
                "prediction": ">50K" if pred_int == 1 else "<=50K",
                "predicted_class": pred_int,
                "threshold_used": round(threshold, 4),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score records with trained Adult Income model.")
    parser.add_argument("--model", default="models/model.joblib", help="Path to model.joblib.")
    parser.add_argument("--json", dest="json_input", required=True, help="JSON string or path to JSON file.")
    args = parser.parse_args()

    raw_arg = Path(args.json_input)
    payload = json.loads(raw_arg.read_text(encoding="utf-8-sig") if raw_arg.exists() else args.json_input)
    records = payload if isinstance(payload, list) else [payload]

    artifact = load_artifact(args.model)
    print(json.dumps(predict_records(records, artifact), indent=2))


if __name__ == "__main__":
    main()
