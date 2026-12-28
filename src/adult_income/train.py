"""End-to-end training, 5-fold CV benchmarking, threshold tuning, explainability & plots."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from .data import FEATURE_COLS, TARGET_COL, load_adult_data, split_features_target
from .features import build_preprocessor

# Styling for clean, dark-accent publication charts
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#38bdf8", "#818cf8", "#34d399", "#f59e0b", "#94a3b8"]


def build_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    """Define baseline and ensemble candidate pipelines."""
    return {
        "dummy_baseline": Pipeline(
            [
                ("preprocess", build_preprocessor(use_feature_engineering=False)),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor(use_feature_engineering=False)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor(use_feature_engineering=True)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=16,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocess", build_preprocessor(use_feature_engineering=True)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.06,
                        max_iter=260,
                        max_leaf_nodes=31,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def tune_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    """Select optimal probability threshold for F1 strictly on out-of-fold train predictions."""
    thresholds = np.linspace(0.15, 0.85, 141)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4), round(best_f1, 4)


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute comprehensive binary classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
    }


def compute_slice_fairness(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_proba: np.ndarray,
    threshold: float,
    column: str = "sex",
) -> dict[str, dict[str, float]]:
    """Compute subgroup performance metrics for responsible-AI auditing."""
    results: dict[str, dict[str, float]] = {}
    y_arr = y_test.to_numpy()
    y_pred = (y_proba >= threshold).astype(int)
    groups = X_test[column].fillna("Unknown").astype(str)

    for grp in sorted(groups.unique()):
        mask = (groups == grp).to_numpy()
        if mask.sum() < 50:
            continue
        yg, yp, ypr = y_arr[mask], y_pred[mask], y_proba[mask]
        tn, fp, fn, tp = confusion_matrix(yg, yp, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        results[grp] = {
            "count": int(mask.sum()),
            "positive_rate_true": round(float(yg.mean()), 4),
            "selection_rate_pred": round(float(yp.mean()), 4),
            "accuracy": round(float(accuracy_score(yg, yp)), 4),
            "f1": round(float(f1_score(yg, yp, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yg, ypr)), 4) if len(np.unique(yg)) > 1 else 0.0,
            "tpr": round(float(tpr), 4),
            "fpr": round(float(fpr), 4),
        }
    return results


def plot_eda(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Adult Census Income — Exploratory Data Analysis", fontsize=15, fontweight="bold")

    # 1. Target balance
    counts = df[TARGET_COL].value_counts()
    axes[0, 0].bar(counts.index, counts.values, color=["#38bdf8", "#818cf8"])
    axes[0, 0].set_title("Target Distribution (Income Band)")
    axes[0, 0].set_ylabel("Records")
    axes[0, 0].set_ylim(0, counts.max() * 1.18)
    for idx, val in enumerate(counts.values):
        axes[0, 0].text(idx, val + counts.max() * 0.025, f"{val:,}\n({val / len(df):.1%})", ha="center", fontsize=9)

    # 2. Age distribution by income
    sns.histplot(
        data=df, x="age", hue=TARGET_COL, bins=30, element="step",
        stat="density", common_norm=False, ax=axes[0, 1], palette=["#38bdf8", "#34d399"],
    )
    axes[0, 1].set_title("Age Density by Income Band")

    # 3. Positive rate by education level
    edu_rate = (
        df.assign(high=(df[TARGET_COL] == ">50K").astype(int))
        .groupby("education")["high"]
        .mean()
        .sort_values()
    )
    edu_rate.plot(kind="barh", ax=axes[1, 0], color="#818cf8")
    axes[1, 0].set_title("Share Earning >50K by Education")
    axes[1, 0].set_xlabel("Proportion >50K")

    # 4. Hours per week by income
    sns.boxplot(
        data=df, x=TARGET_COL, y="hours_per_week",
        hue=TARGET_COL, legend=False, ax=axes[1, 1], palette=["#38bdf8", "#34d399"],
    )
    axes[1, 1].set_title("Weekly Working Hours by Income Band")
    axes[1, 1].set_xlabel("Income Band")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(cv_summary: dict[str, Any], out_path: Path) -> None:
    labels = {
        "dummy_baseline": "Dummy\n(Most Freq.)",
        "logistic_regression": "Logistic\nRegression",
        "random_forest": "Random\nForest",
        "hist_gradient_boosting": "HistGradient\nBoosting",
    }
    names = [labels[k] for k in cv_summary]
    metrics = ["roc_auc", "pr_auc", "f1"]
    titles = ["ROC-AUC", "PR-AUC (Avg. Precision)", "F1 Score"]
    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (m, t) in enumerate(zip(metrics, titles)):
        means = [cv_summary[k][f"{m}_mean"] for k in cv_summary]
        stds = [cv_summary[k][f"{m}_std"] for k in cv_summary]
        bars = ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=4, label=t, color=PALETTE[i])
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("5-Fold Stratified CV Score")
    ax.set_title("Model Benchmark — 5-Fold Stratified Cross-Validation (Mean ± Std)", fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr(y_test: np.ndarray, test_probas: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    display_names = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "hist_gradient_boosting": "HistGradientBoosting",
    }
    for i, (k, proba) in enumerate(test_probas.items()):
        if k == "dummy_baseline":
            continue
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, lw=2.2, color=PALETTE[i], label=f"{display_names[k]} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        axes[1].plot(rec, prec, lw=2.2, color=PALETTE[i], label=f"{display_names[k]} (AP={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.2, label="Random")
    axes[0].set_title("ROC Curves (Held-out Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    pos_rate = y_test.mean()
    axes[1].axhline(pos_rate, linestyle="--", color="#94a3b8", lw=1.2, label=f"Baseline ({pos_rate:.2f})")
    axes[1].set_title("Precision-Recall Curves (Held-out Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cm_calibration(
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    model_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"],
        ax=axes[0], cbar=False,
    )
    axes[0].set_title(f"Confusion Matrix — {model_name}\n(Tuned Threshold = {threshold:.2f})", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy="uniform")
    axes[1].plot(prob_pred, prob_true, "o-", lw=2, color="#34d399", label=model_name)
    axes[1].plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect Calibration")
    axes[1].set_title("Probability Calibration Curve", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Positive Fraction")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(importances: list[dict[str, float]], model_name: str, out_path: Path) -> None:
    top = importances[:14][::-1]
    names = [r["feature"] for r in top]
    means = [r["mean_drop_roc_auc"] for r in top]
    stds = [r["std"] for r in top]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(names, means, xerr=stds, color="#38bdf8", capsize=3)
    ax.set_xlabel("Mean ROC-AUC Drop When Permuted (Higher = More Important)")
    ax.set_title(f"Permutation Feature Importance — {model_name}", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fairness(slice_metrics: dict[str, dict[str, float]], out_path: Path) -> None:
    groups = list(slice_metrics.keys())
    metric_keys = ["roc_auc", "tpr", "fpr", "selection_rate_pred"]
    metric_labels = ["ROC-AUC", "True Positive Rate", "False Positive Rate", "Pred. >50K Rate"]

    x = np.arange(len(groups))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (mk, ml) in enumerate(zip(metric_keys, metric_labels)):
        vals = [slice_metrics[g][mk] for g in groups]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=ml, color=PALETTE[i])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={slice_metrics[g]['count']:,})" for g in groups])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric Value")
    ax.set_title("Responsible AI Slice Audit by Subgroup (sex) — Test Set", fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_training(
    csv_path: str | None = None,
    output_dir: str | Path = ".",
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    out = Path(output_dir)
    models_dir = out / "models"
    reports_dir = out / "reports"
    figures_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and cleaning Adult Census Income dataset...")
    df = load_adult_data(csv_path)
    X_train, X_test, y_train, y_test = split_features_target(
        df, test_size=0.2, random_state=random_state
    )
    print(f"      Rows after deduplication: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")
    plot_eda(df, figures_dir / "eda_overview.png")

    print(f"[2/6] Running {cv_folds}-fold Stratified CV across 4 models...")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    candidates = build_candidates(random_state=random_state)
    cv_summary: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}
    test_probas: dict[str, np.ndarray] = {}

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "accuracy": "accuracy",
    }

    for name, pipe in candidates.items():
        scores = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_summary[name] = {
            f"{m}_mean": round(float(scores[f"test_{m}"].mean()), 4)
            for m in scoring
        }
        cv_summary[name].update(
            {
                f"{m}_std": round(float(scores[f"test_{m}"].std()), 4)
                for m in scoring
            }
        )
        print(
            f"      {name:24s} | CV ROC-AUC={cv_summary[name]['roc_auc_mean']:.4f} "
            f"± {cv_summary[name]['roc_auc_std']:.4f} | "
            f"PR-AUC={cv_summary[name]['pr_auc_mean']:.4f} | F1={cv_summary[name]['f1_mean']:.4f}"
        )
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        test_probas[name] = pipe.predict_proba(X_test)[:, 1]

    plot_model_comparison(cv_summary, figures_dir / "model_comparison.png")
    plot_roc_pr(y_test.to_numpy(), test_probas, figures_dir / "roc_pr_curves.png")

    # Select best model by CV ROC-AUC (excluding dummy)
    best_name = max(
        (k for k in cv_summary if k != "dummy_baseline"),
        key=lambda k: cv_summary[k]["roc_auc_mean"],
    )
    best_pipe = fitted_models[best_name]
    print(f"[3/6] Best model selected by CV ROC-AUC: {best_name}")

    # Tune decision threshold using OOF probabilities inside X_train only (zero test leakage)
    print("[4/6] Tuning F1 decision threshold via out-of-fold train predictions...")
    oof_proba = cross_val_predict(
        build_candidates(random_state=random_state)[best_name],
        X_train,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    tuned_threshold, oof_f1 = tune_f1_threshold(y_train.to_numpy(), oof_proba)
    print(f"      OOF-tuned threshold: {tuned_threshold:.2f} (OOF F1={oof_f1:.4f})")

    best_test_proba = test_probas[best_name]
    test_default = evaluate_predictions(y_test.to_numpy(), best_test_proba, 0.5)
    test_tuned = evaluate_predictions(y_test.to_numpy(), best_test_proba, tuned_threshold)
    print(
        f"      Test @0.50 -> ROC-AUC={test_default['roc_auc']:.4f} | "
        f"PR-AUC={test_default['pr_auc']:.4f} | F1={test_default['f1']:.4f} | Acc={test_default['accuracy']:.4f}"
    )
    print(
        f"      Test @{tuned_threshold:.2f} -> ROC-AUC={test_tuned['roc_auc']:.4f} | "
        f"PR-AUC={test_tuned['pr_auc']:.4f} | F1={test_tuned['f1']:.4f} | Acc={test_tuned['accuracy']:.4f}"
    )

    plot_cm_calibration(
        y_test.to_numpy(),
        best_test_proba,
        tuned_threshold,
        best_name,
        figures_dir / "confusion_matrix_calibration.png",
    )

    print("[5/6] Computing permutation feature importance & subgroup fairness audit...")
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=8,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
    )
    importances = sorted(
        [
            {
                "feature": feat,
                "mean_drop_roc_auc": round(float(mean), 5),
                "std": round(float(std), 5),
            }
            for feat, mean, std in zip(FEATURE_COLS, perm.importances_mean, perm.importances_std)
        ],
        key=lambda r: r["mean_drop_roc_auc"],
        reverse=True,
    )
    plot_importance(importances, best_name, figures_dir / "feature_importance.png")

    fairness_sex = compute_slice_fairness(
        X_test, y_test, best_test_proba, tuned_threshold, column="sex"
    )
    plot_fairness(fairness_sex, figures_dir / "fairness_slice_analysis.png")

    print("[6/6] Saving model bundle and reports/metrics.json...")
    clf_report = classification_report(
        y_test,
        (best_test_proba >= tuned_threshold).astype(int),
        target_names=["<=50K", ">50K"],
        output_dict=True,
    )
    metrics: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "UCI Adult Census Income (OpenML version=2)",
            "rows_deduplicated": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate_gt_50k": round(float((df[TARGET_COL] == ">50K").mean()), 4),
            "cv_folds": cv_folds,
            "random_state": random_state,
        },
        "cv_benchmark": cv_summary,
        "selected_model": best_name,
        "oof_tuned_threshold": tuned_threshold,
        "oof_best_f1": oof_f1,
        "test_metrics_all_models_at_0_5": {
            k: evaluate_predictions(y_test.to_numpy(), v, 0.5)
            for k, v in test_probas.items()
            if k != "dummy_baseline"
        },
        "test_metrics_selected_default_0_5": test_default,
        "test_metrics_selected_tuned": test_tuned,
        "classification_report_tuned": clf_report,
        "permutation_importance": importances,
        "fairness_audit_by_sex": fairness_sex,
    }

    artifact = {
        "model": best_pipe,
        "model_name": best_name,
        "threshold": tuned_threshold,
        "features": FEATURE_COLS,
        "trained_at_utc": metrics["generated_at_utc"],
        "test_roc_auc": test_tuned["roc_auc"],
    }
    joblib.dump(artifact, models_dir / "model.joblib")
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Done! Saved model artifact, metrics.json, and 6 figures.")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Adult Census Income ML pipeline.")
    parser.add_argument("--csv", type=str, default=None, help="Optional path to local adult.csv.")
    parser.add_argument("--output-dir", type=str, default=".", help="Project root output directory.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of StratifiedKFold splits.")
    args = parser.parse_args()
    run_training(csv_path=args.csv, output_dir=args.output_dir, cv_folds=args.cv_folds)


if __name__ == "__main__":
    main()
