"""
TruthLens AI — Phase 1: Model Evaluation & Diagnostic Plots
============================================================

Generates publication-quality evaluation visuals and full classification reports
strictly from REAL held-out test predictions saved by `train.py`:

  - Model comparison bar chart (Accuracy, F1-macro, ROC-AUC)
  - Confusion Matrix for the best calibrated model
  - ROC curves comparing all 8 supervised models
  - Probability Calibration Curve (reliability diagram) for the best model
  - Text Classification Report & sample false positives / false negatives
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_dataset(dataset_name: str) -> None:
    pred_path = REPORTS_DIR / f"{dataset_name}_test_predictions.json"
    meta_path = MODELS_DIR / f"{dataset_name}_metadata.json"
    lb_path = REPORTS_DIR / f"{dataset_name}_leaderboard.csv"
    test_csv = EN_PROCESSED_DIR / dataset_name / "test.csv"

    with open(pred_path, encoding="utf-8") as f:
        preds = json.load(f)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    lb = pd.read_csv(lb_path)
    test_df = pd.read_csv(test_csv)
    y_test = np.array(preds["y_test"])
    best_proba = np.array(preds["best_calibrated_proba"])
    best_pred = (best_proba >= 0.5).astype(int)

    # 1. Comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_df = lb.melt(
        id_vars="model",
        value_vars=["test_accuracy", "test_f1_macro", "test_roc_auc"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {
        "test_accuracy": "Accuracy",
        "test_f1_macro": "F1 (Macro)",
        "test_roc_auc": "ROC-AUC",
    }
    plot_df["metric"] = plot_df["metric"].map(metric_labels)
    sns.barplot(data=plot_df, y="model", x="score", hue="metric", ax=ax, orient="h")
    ax.set_xlim(0.35, 1.0)
    ax.set_title(f"TruthLens AI — {dataset_name.upper()} Model Comparison (Real Held-Out Test Set)")
    ax.set_xlabel("Score")
    ax.set_ylabel("")
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / f"{dataset_name}_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix + ROC + Calibration triptych
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 2a. Confusion Matrix
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
        xticklabels=["Pred: Real/True(0)", "Pred: Fake/False(1)"],
        yticklabels=["Actual: Real/True(0)", "Actual: Fake/False(1)"],
    )
    axes[0].set_title(f"Confusion Matrix\n({meta['selected_model']})")

    # 2b. ROC Curves
    for m_name, m_data in preds["models"].items():
        yt = np.array(m_data["y_true"])
        yp = np.array(m_data["y_proba"])
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        axes[1].plot(fpr, tpr, label=f"{m_name} ({auc:.3f})", linewidth=1.6)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (0.500)")
    axes[1].set_title(f"ROC Curves — {dataset_name.upper()}")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=7.2, loc="lower right")

    # 2c. Calibration curve (reliability diagram)
    prob_true, prob_pred = calibration_curve(y_test, best_proba, n_bins=10, strategy="uniform")
    axes[2].plot(prob_pred, prob_true, "o-", label=f"{meta['selected_model']} (calibrated)")
    axes[2].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axes[2].set_title("Probability Calibration Curve")
    axes[2].set_xlabel("Mean Predicted Probability (Fake/False)")
    axes[2].set_ylabel("Actual Fraction Positive")
    axes[2].legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    fig.savefig(REPORTS_DIR / f"{dataset_name}_diagnostics.png", dpi=150)
    plt.close(fig)

    # 3. Full classification report text
    report_txt = classification_report(
        y_test, best_pred,
        target_names=["Class 0 (Real/Mostly True)", "Class 1 (Fake/Misleading)"],
        digits=4,
    )
    with open(REPORTS_DIR / f"{dataset_name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name.upper()}\n")
        f.write(f"Model: {meta['selected_model']} (calibrated={meta['calibrated']})\n")
        f.write(f"Test samples: {len(y_test)}\n\n")
        f.write(report_txt)

    # 4. Save sample false positives & false negatives for error analysis
    err_df = test_df[["text", "binary_label"]].copy()
    err_df["pred_label"] = best_pred
    err_df["prob_fake"] = np.round(best_proba, 4)
    fp_samples = err_df[(err_df["binary_label"] == 0) & (err_df["pred_label"] == 1)].sort_values("prob_fake", ascending=False).head(8)
    fn_samples = err_df[(err_df["binary_label"] == 1) & (err_df["pred_label"] == 0)].sort_values("prob_fake", ascending=True).head(8)
    err_out = {
        "dataset": dataset_name,
        "false_positives_count": int(((err_df["binary_label"] == 0) & (err_df["pred_label"] == 1)).sum()),
        "false_negatives_count": int(((err_df["binary_label"] == 1) & (err_df["pred_label"] == 0)).sum()),
        "top_confident_false_positives": fp_samples.to_dict(orient="records"),
        "top_confident_false_negatives": fn_samples.to_dict(orient="records"),
    }
    with open(REPORTS_DIR / f"{dataset_name}_error_samples.json", "w", encoding="utf-8") as f:
        json.dump(err_out, f, indent=2)

    print(f"[evaluate] {dataset_name.upper()} reports saved to {REPORTS_DIR}")
    print(report_txt)


def main() -> None:
    for ds in ("liar2", "fakenewsnet"):
        evaluate_dataset(ds)


if __name__ == "__main__":
    main()
