"""
TruthLens AI — Phase 2: Decision-Threshold Tuning & Deep Error Analysis
=======================================================================

Why this matters:
  In Phase 1, `Linear SVM (Calibrated)` on FakeNewsNet achieved 78.3% Fake precision
  but only 46.0% Fake recall at the default threshold of 0.50 because FakeNewsNet is
  heavily imbalanced (77% Real vs 23% Fake) and Platt calibration matches the prior.

This module:
  1. Sweeps decision thresholds (0.15 .. 0.85) on the VALIDATION split ONLY
     (keeping `test` strictly untouched for threshold selection!).
  2. Selects the threshold maximizing Macro-F1 (balancing both classes).
  3. Evaluates the chosen threshold ONCE on the held-out `test` split and compares
     before (0.50) vs after (tuned threshold).
  4. Performs deep error-slice analysis:
       - LIAR2 across all 6 original PolitiFact truthfulness ratings
       - FakeNewsNet across PolitiFact vs GossipCop sub-sources
       - Both datasets across claim/headline word-length buckets
  5. Generates publication-quality plots in `reports/phase2/` and updates
     `{dataset}_metadata.json` with the validated threshold & uncertainty band.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, MODELS_DIR

REPORTS_P2 = PROJECT_ROOT / "reports" / "phase2"
REPORTS_P2.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")


def _metrics_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, thr: float) -> Dict[str, Any]:
    y_pred = (y_proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(thr), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_fake": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _length_bucket(wc: int) -> str:
    if wc <= 8:
        return "short (<=8w)"
    if wc <= 18:
        return "medium (9-18w)"
    return "long (>18w)"


def analyze_dataset(dataset_name: str) -> Dict[str, Any]:
    ds_dir = EN_PROCESSED_DIR / dataset_name
    valid_df = pd.read_csv(ds_dir / "valid.csv")
    test_df = pd.read_csv(ds_dir / "test.csv")

    model_path = MODELS_DIR / f"{dataset_name}_best_model.joblib"
    meta_path = MODELS_DIR / f"{dataset_name}_metadata.json"
    pipeline = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    y_val = valid_df["binary_label"].astype(int).to_numpy()
    p_val = pipeline.predict_proba(valid_df["clean_text"].fillna("").astype(str).tolist())[:, 1]

    y_test = test_df["binary_label"].astype(int).to_numpy()
    p_test = pipeline.predict_proba(test_df["clean_text"].fillna("").astype(str).tolist())[:, 1]

    # 1. Sweep thresholds on VALIDATION ONLY
    thresholds = np.linspace(0.15, 0.85, 71)
    sweep = [_metrics_at_threshold(y_val, p_val, t) for t in thresholds]
    best_val = max(sweep, key=lambda r: (r["f1_macro"], r["f1_fake"]))
    opt_thr = best_val["threshold"]

    # 2. Evaluate default (0.50) vs optimal validation threshold ONCE on held-out TEST
    test_default = _metrics_at_threshold(y_test, p_test, 0.50)
    test_tuned = _metrics_at_threshold(y_test, p_test, opt_thr)

    print(f"\n{'='*72}")
    print(f"[{dataset_name.upper()}] Threshold Tuning ({meta['selected_model']})")
    print(f"  Default (0.50) -> Test Acc={test_default['accuracy']:.4f} | "
          f"P={test_default['precision_fake']:.4f} R={test_default['recall_fake']:.4f} | "
          f"F1-macro={test_default['f1_macro']:.4f} | FPR={test_default['false_positive_rate']:.4f} FNR={test_default['false_negative_rate']:.4f}")
    print(f"  Tuned ({opt_thr:.3f})  -> Test Acc={test_tuned['accuracy']:.4f} | "
          f"P={test_tuned['precision_fake']:.4f} R={test_tuned['recall_fake']:.4f} | "
          f"F1-macro={test_tuned['f1_macro']:.4f} | FPR={test_tuned['false_positive_rate']:.4f} FNR={test_tuned['false_negative_rate']:.4f}")

    # Plot Threshold Curve + Confusion Matrix comparison
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    thrs = [r["threshold"] for r in sweep]
    axes[0].plot(thrs, [r["precision_fake"] for r in sweep], label="Precision (Fake)", linewidth=1.8)
    axes[0].plot(thrs, [r["recall_fake"] for r in sweep], label="Recall (Fake)", linewidth=1.8)
    axes[0].plot(thrs, [r["f1_macro"] for r in sweep], label="F1-Macro", linewidth=2.2, linestyle="--")
    axes[0].axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    axes[0].axvline(opt_thr, color="crimson", linestyle="-.", label=f"Best Val ({opt_thr:.2f})")
    axes[0].set_title(f"{dataset_name.upper()} — Validation Threshold Sweep")
    axes[0].set_xlabel("Decision Threshold P(Fake/False)")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)

    for ax, label, m in [
        (axes[1], f"Test CM @ Default 0.50\n(F1-macro={test_default['f1_macro']:.3f})", test_default),
        (axes[2], f"Test CM @ Tuned {opt_thr:.2f}\n(F1-macro={test_tuned['f1_macro']:.3f})", test_tuned),
    ]:
        cm = np.array([
            [m["confusion_matrix"]["tn"], m["confusion_matrix"]["fp"]],
            [m["confusion_matrix"]["fn"], m["confusion_matrix"]["tp"]],
        ])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"],
        )
        ax.set_title(label)

    plt.tight_layout()
    fig.savefig(REPORTS_P2 / f"{dataset_name}_threshold_tuning.png", dpi=150)
    plt.close(fig)

    # 3. Error-slice analysis on TEST
    test_err = test_df.copy()
    test_err["prob_fake"] = p_test
    test_err["pred_tuned"] = (p_test >= opt_thr).astype(int)
    test_err["correct"] = (test_err["pred_tuned"] == test_err["binary_label"]).astype(int)
    test_err["length_bucket"] = test_err["word_count"].map(_length_bucket)

    slices: Dict[str, Any] = {}

    # Length bucket slice (both datasets)
    len_order = ["short (<=8w)", "medium (9-18w)", "long (>18w)"]
    len_rows = []
    for b in len_order:
        sub = test_err[test_err["length_bucket"] == b]
        if len(sub) == 0:
            continue
        len_rows.append({
            "bucket": b,
            "count": int(len(sub)),
            "accuracy": round(float(sub["correct"].mean()), 4),
            "avg_prob_fake": round(float(sub["prob_fake"].mean()), 4),
        })
    slices["by_length"] = len_rows

    if dataset_name == "liar2" and "orig_label_name" in test_err.columns:
        label_order = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
        orig_rows = []
        for lname in label_order:
            sub = test_err[test_err["orig_label_name"] == lname]
            if len(sub) == 0:
                continue
            orig_rows.append({
                "orig_label": lname,
                "count": int(len(sub)),
                "binary_target": int(sub["binary_label"].iloc[0]),
                "accuracy": round(float(sub["correct"].mean()), 4),
                "mean_prob_fake": round(float(sub["prob_fake"].mean()), 4),
            })
        slices["by_orig_label"] = orig_rows

        # Plot LIAR2 6-class slice
        odf = pd.DataFrame(orig_rows)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
        sns.barplot(data=odf, x="orig_label", y="accuracy", hue="binary_target", dodge=False, ax=axes[0], palette="coolwarm")
        axes[0].set_ylim(0, 1.0)
        axes[0].set_title("LIAR2 Test Accuracy by Original PolitiFact Label")
        axes[0].set_ylabel("Accuracy (at tuned threshold)")
        axes[0].tick_params(axis="x", rotation=20)
        axes[0].legend(title="Binary Target", fontsize=8)

        sns.barplot(data=odf, x="orig_label", y="mean_prob_fake", color="steelblue", ax=axes[1])
        axes[1].axhline(opt_thr, color="crimson", linestyle="--", label=f"Threshold ({opt_thr:.2f})")
        axes[1].set_ylim(0, 1.0)
        axes[1].set_title("Mean Predicted P(Misleading/False) by True Rating")
        axes[1].set_ylabel("Mean Calibrated P(Fake/False)")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(REPORTS_P2 / "liar2_error_slices.png", dpi=150)
        plt.close(fig)

    if dataset_name == "fakenewsnet" and "sub_source" in test_err.columns:
        sub_rows = []
        for sname in sorted(test_err["sub_source"].dropna().unique()):
            sub = test_err[test_err["sub_source"] == sname]
            sub_rows.append({
                "sub_source": sname,
                "count": int(len(sub)),
                "fake_rate": round(float(sub["binary_label"].mean()), 4),
                "accuracy": round(float(sub["correct"].mean()), 4),
                "f1_macro": round(float(f1_score(sub["binary_label"], sub["pred_tuned"], average="macro", zero_division=0)), 4),
            })
        slices["by_sub_source"] = sub_rows

        sdf = pd.DataFrame(sub_rows)
        ldf = pd.DataFrame(len_rows)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        sns.barplot(data=sdf.melt(id_vars="sub_source", value_vars=["accuracy", "f1_macro"]),
                    x="sub_source", y="value", hue="variable", ax=axes[0])
        axes[0].set_ylim(0, 1.0)
        axes[0].set_title("FakeNewsNet Unseen-Publisher Slice: PolitiFact vs GossipCop")
        axes[0].set_ylabel("Score")

        sns.barplot(data=ldf, x="bucket", y="accuracy", color="teal", ax=axes[1])
        axes[1].set_ylim(0, 1.0)
        axes[1].set_title("FakeNewsNet Test Accuracy by Headline Length")
        axes[1].set_ylabel("Accuracy")
        plt.tight_layout()
        fig.savefig(REPORTS_P2 / "fakenewsnet_error_slices.png", dpi=150)
        plt.close(fig)

    # 4. Persist validated optimal threshold + symmetric uncertainty band into metadata JSON
    band_low = round(max(0.05, opt_thr - 0.10), 3)
    band_high = round(min(0.95, opt_thr + 0.10), 3)
    meta["decision_threshold"] = opt_thr
    meta["uncertainty_band"] = [band_low, band_high]
    meta["threshold_tuning"] = {
        "tuned_on": "validation split (maximizing macro-F1)",
        "test_at_0_50": test_default,
        "test_at_tuned_threshold": test_tuned,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save uncertainty coverage check on test split
    uncertain_mask = (p_test >= band_low) & (p_test <= band_high)
    confident_mask = ~uncertain_mask
    uncertainty_stats = {
        "band": [band_low, band_high],
        "uncertain_fraction": round(float(uncertain_mask.mean()), 4),
        "uncertain_count": int(uncertain_mask.sum()),
        "confident_accuracy": round(float(((p_test[confident_mask] >= opt_thr).astype(int) == y_test[confident_mask]).mean()), 4) if confident_mask.any() else None,
        "uncertain_accuracy": round(float(((p_test[uncertain_mask] >= opt_thr).astype(int) == y_test[uncertain_mask]).mean()), 4) if uncertain_mask.any() else None,
    }
    print(f"  Uncertainty band {uncertainty_stats['band']}: "
          f"abstained={uncertainty_stats['uncertain_fraction']:.1%} | "
          f"Confident Acc={uncertainty_stats['confident_accuracy']} vs Uncertain Acc={uncertainty_stats['uncertain_accuracy']}")

    report = {
        "dataset": dataset_name,
        "model_name": meta["selected_model"],
        "optimal_val_threshold": opt_thr,
        "test_at_0_50": test_default,
        "test_at_tuned": test_tuned,
        "uncertainty_analysis": uncertainty_stats,
        "error_slices": slices,
    }
    (REPORTS_P2 / f"{dataset_name}_threshold_and_errors.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    for ds in ("liar2", "fakenewsnet"):
        analyze_dataset(ds)
    print(f"\n[threshold_analysis] Saved Phase 2 reports & charts to {REPORTS_P2}")


if __name__ == "__main__":
    main()
