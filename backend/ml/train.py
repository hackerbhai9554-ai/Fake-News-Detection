"""
TruthLens AI — Phase 1: Multi-Algorithm Supervised ML Training & Calibration
============================================================================

Trains and compares 8 supervised Machine Learning classifiers on real processed
datasets using TF-IDF (word unigrams + bigrams):

  1. Logistic Regression       (strong sparse-text linear baseline)
  2. Multinomial Naive Bayes   (fast probabilistic bag-of-words baseline)
  3. Linear SVM (Calibrated)   (high-margin text classifier + Platt calibration)
  4. Decision Tree             (simple interpretable non-linear baseline)
  5. Random Forest             (bagged ensemble of trees)
  6. K-Nearest Neighbors       (cosine-distance instance-based classifier)
  7. Gradient Boosting         (boosted trees on truncated SVD dense features)
  8. XGBoost                   (regularized gradient boosting on SVD features)

Why SVD for Gradient Boosting / XGBoost?
  TF-IDF creates ~15,000+ sparse columns. Tree boosters run dramatically faster
  and generalize better on compact dense latent semantic features (TruncatedSVD,
  128 components) on an 8 GB M1 laptop, while linear/NB/SVM/KNN consume the full
  sparse TF-IDF matrix directly!

Reliability principles enforced:
  - TF-IDF and SVD are fitted ONLY on the training split (zero leakage!).
  - Stratified 5-fold CV is computed on train only to verify stability.
  - Final evaluation runs on the held-out `test` split (never touched for tuning).
  - Probabilities are calibrated with `CalibratedClassifierCV(method="sigmoid")`.
  - Best model is chosen by **macro F1** (balanced across classes), NOT raw accuracy.
  - Model artifacts are versioned and saved with real measured metrics metadata.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR


def _build_model_specs(scale_pos_weight: float = 1.0) -> List[Tuple[str, str, Any]]:
    """
    Returns list of (display_name, feature_mode, estimator).
    feature_mode:
      - 'tfidf': full sparse TF-IDF matrix
      - 'svd':   TF-IDF -> TruncatedSVD(128) dense matrix (efficient for tree boosters)
    """
    specs: List[Tuple[str, str, Any]] = [
        (
            "Logistic Regression",
            "tfidf",
            LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced", random_state=42),
        ),
        (
            "Multinomial Naive Bayes",
            "tfidf",
            MultinomialNB(alpha=0.5),
        ),
        (
            "Linear SVM (Calibrated)",
            "tfidf",
            CalibratedClassifierCV(
                estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=42),
                method="sigmoid",
                cv=3,
            ),
        ),
        (
            "Decision Tree",
            "tfidf",
            DecisionTreeClassifier(max_depth=20, min_samples_leaf=5, class_weight="balanced", random_state=42),
        ),
        (
            "Random Forest",
            "tfidf",
            RandomForestClassifier(
                n_estimators=200, max_depth=35, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            ),
        ),
        (
            "K-Nearest Neighbors",
            "tfidf",
            KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance", n_jobs=-1),
        ),
        (
            "Gradient Boosting (SVD)",
            "svd",
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42,
            ),
        ),
    ]

    if _HAS_XGB:
        specs.append((
            "XGBoost (SVD)",
            "svd",
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.06,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
            ),
        ))
    return specs


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_fake": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_and_evaluate_dataset(dataset_name: str, max_features: int = 15000) -> Dict[str, Any]:
    """Train all 8 classifiers on a processed dataset and save the best calibrated bundle."""
    ds_dir = EN_PROCESSED_DIR / dataset_name
    train_df = pd.read_csv(ds_dir / "train.csv")
    valid_df = pd.read_csv(ds_dir / "valid.csv")
    test_df = pd.read_csv(ds_dir / "test.csv")

    X_train_text = train_df["clean_text"].fillna("").astype(str).tolist()
    y_train = train_df["binary_label"].astype(int).to_numpy()

    X_valid_text = valid_df["clean_text"].fillna("").astype(str).tolist()
    y_valid = valid_df["binary_label"].astype(int).to_numpy()

    X_test_text = test_df["clean_text"].fillna("").astype(str).tolist()
    y_test = test_df["binary_label"].astype(int).to_numpy()

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = round(n_neg / max(n_pos, 1), 3)

    print(f"\n{'='*72}")
    print(f"Dataset: {dataset_name.upper()} | train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")
    print(f"Class balance (train): Real/MostlyTrue(0)={n_neg}, Fake/Misleading(1)={n_pos}, scale_pos_weight={scale_pos_weight}")
    print(f"{'='*72}")

    # Shared leak-free TF-IDF vectorizer fitted ONLY on train
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_valid_tfidf = vectorizer.transform(X_valid_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # Compact latent space for tree boosters (also fitted ONLY on train!)
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_valid_svd = svd.transform(X_valid_tfidf)
    X_test_svd = svd.transform(X_test_tfidf)
    explained_var = round(float(svd.explained_variance_ratio_.sum()), 4)
    print(f"TF-IDF vocab={len(vectorizer.vocabulary_)} | SVD(128) explained variance={explained_var:.2%}")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Tuple[str, Any]] = {}
    roc_data: Dict[str, Dict[str, List[float]]] = {}

    for name, mode, est in _build_model_specs(scale_pos_weight=scale_pos_weight):
        t0 = time.perf_counter()
        Xtr = X_train_tfidf if mode == "tfidf" else X_train_svd
        Xva = X_valid_tfidf if mode == "tfidf" else X_valid_svd
        Xte = X_test_tfidf if mode == "tfidf" else X_test_svd

        # 3-fold CV on train split for stability check
        cv_f1 = cross_val_score(est, Xtr, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)

        # Fit on full train split
        est.fit(Xtr, y_train)
        fit_sec = round(time.perf_counter() - t0, 2)

        val_proba = est.predict_proba(Xva)[:, 1]
        val_pred = (val_proba >= 0.5).astype(int)
        val_metrics = _compute_metrics(y_valid, val_pred, val_proba)

        test_proba = est.predict_proba(Xte)[:, 1]
        test_pred = (test_proba >= 0.5).astype(int)
        test_metrics = _compute_metrics(y_test, test_pred, test_proba)

        row = {
            "model_name": name,
            "feature_mode": mode,
            "cv_f1_macro_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_macro_std": round(float(cv_f1.std()), 4),
            "fit_seconds": fit_sec,
            "valid": val_metrics,
            "test": test_metrics,
        }
        results.append(row)
        fitted_models[name] = (mode, est)
        roc_data[name] = {
            "y_true": y_test.tolist(),
            "y_proba": [round(float(p), 5) for p in test_proba],
        }
        print(
            f"  {name:<26} | CV-F1={cv_f1.mean():.4f}±{cv_f1.std():.4f} | "
            f"Val-F1={val_metrics['f1_macro']:.4f} | "
            f"Test Acc={test_metrics['accuracy']:.4f}  F1-macro={test_metrics['f1_macro']:.4f}  "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}  Brier={test_metrics['brier_score']:.4f}  ({fit_sec}s)"
        )

    # Select best model using VALIDATION macro F1 (so test stays strictly untouched for selection!)
    best_row = max(results, key=lambda r: (r["valid"]["f1_macro"], r["valid"]["roc_auc"]))
    best_name = best_row["model_name"]
    best_mode, best_est = fitted_models[best_name]
    print(f"\n>>> Best model selected on VALIDATION macro-F1: {best_name} "
          f"(Val F1-macro={best_row['valid']['f1_macro']:.4f}, Test F1-macro={best_row['test']['f1_macro']:.4f})")

    # Calibrate best model probability on validation? Better: wrap calibrated pipeline using CV on train
    # if it wasn't already calibrated (DecisionTree / RF / NB / LR often benefit from Platt scaling).
    raw_brier = best_row["test"]["brier_score"]
    Xtr_best = X_train_tfidf if best_mode == "tfidf" else X_train_svd
    Xte_best = X_test_tfidf if best_mode == "tfidf" else X_test_svd

    if "Calibrated" not in best_name:
        print(f"    Applying sigmoid (Platt) probability calibration to {best_name}...")
        cal_est = CalibratedClassifierCV(estimator=best_est, method="sigmoid", cv=3)
        cal_est.fit(Xtr_best, y_train)
        cal_proba = cal_est.predict_proba(Xte_best)[:, 1]
        cal_pred = (cal_proba >= 0.5).astype(int)
        cal_metrics = _compute_metrics(y_test, cal_pred, cal_proba)
        print(f"    Brier score: uncalibrated={raw_brier:.4f} -> calibrated={cal_metrics['brier_score']:.4f} | "
              f"Test ROC-AUC={cal_metrics['roc_auc']:.4f}, F1-macro={cal_metrics['f1_macro']:.4f}")
        final_model = cal_est
        final_metrics = cal_metrics
        is_calibrated = True
    else:
        final_model = best_est
        final_metrics = best_row["test"]
        is_calibrated = True

    # Build a single self-contained sklearn Pipeline so inference is 100% consistent
    if best_mode == "tfidf":
        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf", final_model),
        ])
    else:
        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("svd", svd),
            ("clf", final_model),
        ])

    # Versioned artifact saving
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version_tag = f"{dataset_name}_v1_{timestamp}"
    model_path = MODELS_DIR / f"{dataset_name}_best_model.joblib"
    joblib.dump(pipeline, model_path)

    # Also save an uncalibrated LogisticRegression explainer-friendly baseline if not best,
    # useful for Phase 2 LIME/SHAP comparisons.
    lr_mode, lr_est = fitted_models["Logistic Regression"]
    lr_pipeline = Pipeline([("tfidf", vectorizer), ("clf", lr_est)])
    joblib.dump(lr_pipeline, MODELS_DIR / f"{dataset_name}_logreg_baseline.joblib")

    metadata = {
        "version": version_tag,
        "dataset": dataset_name,
        "trained_at_utc": timestamp,
        "selected_model": best_name,
        "feature_mode": best_mode,
        "calibrated": is_calibrated,
        "label_names": {
            "0": "Likely Mostly True / Reliable Pattern" if dataset_name == "liar2" else "Real Headline Pattern",
            "1": "Likely Misleading / False Pattern" if dataset_name == "liar2" else "Fake Headline Pattern",
        },
        "uncertainty_band": [0.40, 0.60],
        "tfidf_vocab_size": len(vectorizer.vocabulary_),
        "svd_explained_variance": explained_var,
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df),
        "final_test_metrics": final_metrics,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "comparison": results,
    }

    with open(MODELS_DIR / f"{dataset_name}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save raw test probabilities for evaluate.py plots (ROC & Calibration curves)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / f"{dataset_name}_test_predictions.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": dataset_name,
            "best_model": best_name,
            "best_calibrated_proba": [round(float(p), 5) for p in pipeline.predict_proba(X_test_text)[:, 1]],
            "y_test": y_test.tolist(),
            "models": roc_data,
        }, f)

    # Save CSV leaderboard
    leaderboard_rows = []
    for r in results:
        leaderboard_rows.append({
            "model": r["model_name"],
            "features": r["feature_mode"],
            "cv_f1_macro": r["cv_f1_macro_mean"],
            "val_f1_macro": r["valid"]["f1_macro"],
            "test_accuracy": r["test"]["accuracy"],
            "test_precision_fake": r["test"]["precision_fake"],
            "test_recall_fake": r["test"]["recall_fake"],
            "test_f1_fake": r["test"]["f1_fake"],
            "test_f1_macro": r["test"]["f1_macro"],
            "test_roc_auc": r["test"]["roc_auc"],
            "test_brier": r["test"]["brier_score"],
            "fit_seconds": r["fit_seconds"],
        })
    pd.DataFrame(leaderboard_rows).sort_values("test_f1_macro", ascending=False).to_csv(
        REPORTS_DIR / f"{dataset_name}_leaderboard.csv", index=False
    )

    return metadata


def main() -> None:
    print(f"[train] XGBoost available: {_HAS_XGB}")
    liar_meta = train_and_evaluate_dataset("liar2", max_features=15000)
    fnn_meta = train_and_evaluate_dataset("fakenewsnet", max_features=15000)

    # Bonus diagnostic on LIAR2 strict/clear subset (excluding borderline barely-true & half-true)
    # so the student can see HOW much label ambiguity affects accuracy!
    print("\n--- Diagnostic: LIAR2 Strict Subset (pants-fire/false vs mostly-true/true) ---")
    ds_dir = EN_PROCESSED_DIR / "liar2"
    tr = pd.read_csv(ds_dir / "train.csv")
    te = pd.read_csv(ds_dir / "test.csv")
    tr_s = tr[tr["is_clear_label"] == 1]
    te_s = te[te["is_clear_label"] == 1]
    pipe_strict = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe_strict.fit(tr_s["clean_text"].fillna(""), tr_s["binary_label"].astype(int))
    sp = pipe_strict.predict_proba(te_s["clean_text"].fillna(""))[:, 1]
    sy = te_s["binary_label"].astype(int).to_numpy()
    strict_metrics = _compute_metrics(sy, (sp >= 0.5).astype(int), sp)
    print(f"  Strict LIAR2 (train={len(tr_s)}, test={len(te_s)}): "
          f"Acc={strict_metrics['accuracy']:.4f}, F1-macro={strict_metrics['f1_macro']:.4f}, "
          f"ROC-AUC={strict_metrics['roc_auc']:.4f}")

    with open(REPORTS_DIR / "liar2_strict_diagnostic.json", "w", encoding="utf-8") as f:
        json.dump({
            "description": "Diagnostic excluding borderline labels (barely-true=2, half-true=3)",
            "train_rows": len(tr_s),
            "test_rows": len(te_s),
            "metrics": strict_metrics,
        }, f, indent=2)

    print("\n[train] Completed! Saved models to:", MODELS_DIR)
    print(f"  - LIAR2 best:       {liar_meta['selected_model']} (F1-macro={liar_meta['final_test_metrics']['f1_macro']:.4f})")
    print(f"  - FakeNewsNet best: {fnn_meta['selected_model']} (F1-macro={fnn_meta['final_test_metrics']['f1_macro']:.4f})")


if __name__ == "__main__":
    main()
