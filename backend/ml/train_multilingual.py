"""
TruthLens AI — Phase 3: Hindi Dataset Preparation, Shortcut Audit & Training
============================================================================

Uses the real, public **QCRI/LlamaLens-Hindi (`fake-news`)** dataset
(CC-BY-NC-SA-4.0, official `train`/`dev`/`test` JSON splits).

IMPORTANT RESEARCH INTEGRITY CHECKS (documented transparently!):
  1. Deduplication inside & across `train`, `dev` (`valid`), and `test` splits
     using NFC-normalized canonical Hindi text (`normalize_hindi_for_dedup`).
  2. Removes web-scraping boilerplate artifacts (e.g., BBC Hindi navigation text
     like "छोड़कर ये भी पढ़ें आगे बढ़ें") so the model does not memorize website chrome.
  3. **Clever-Hans / Dataset-Shortcut Audit**:
     Because `LlamaLens-Hindi` `fake-news` contains *fact-check/debunk* articles
     labeled `Fake` alongside standard news articles labeled `Real`, naive models
     can achieve suspiciously high (~0.95–0.99) accuracy by detecting words like
     "हक़ीक़त" (reality check), "दावा" (claim), or "सोशल मीडिया" (social media)
     rather than genuine truthfulness! We MEASURE and REPORT:
       - Full-article text performance (with boilerplate stripped)
       - **Headline-only** performance (harder, more realistic!)
       - Top linear weights (to expose any fact-check-style vocabulary cues!)
  4. **Separate EN vs HI evaluation**:
     Never silently blends English and Hindi metrics into one misleading average.
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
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

from backend.config import HI_PROCESSED_DIR, HI_RAW_DIR, MODELS_DIR
from backend.ml.hindi_preprocess import clean_hindi_text, normalize_hindi_for_dedup

REPORTS_P3 = PROJECT_ROOT / "reports" / "phase3"
REPORTS_P3.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")

# Known scraping/navigation boilerplate substrings discovered during EDA
_BOILERPLATE_PATTERNS = [
    re.compile(r"छोड़कर\s+ये\s+भी\s+पढ़ें\s+आगे\s+बढ़ें"),
    re.compile(r"ये\s+भी\s+पढ़ें\s*:?"),
    re.compile(r"बीबीसी\s+हिंदी\s+के\s+लिए"),
    re.compile(r"सोशल\s+मीडिया\s+पर\s+हमें\s+फ़ॉलो\s+करें"),
    re.compile(r"-\s*प्रेस\s+रिव्यू"),
]


def _strip_boilerplate(text: str) -> str:
    s = str(text or "")
    for pat in _BOILERPLATE_PATTERNS:
        s = pat.sub(" ", s)
    return s.strip()


def _extract_headline(text: str) -> str:
    """Extract first line / headline before double newline (or first 140 chars)."""
    s = _strip_boilerplate(text)
    parts = [p.strip() for p in re.split(r"\n{1,}", s) if p.strip()]
    if parts:
        return parts[0][:240]
    return s[:240]


def prepare_llamalens_hindi() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load, inspect, strip boilerplate, deduplicate across splits, and save processed CSVs."""
    raw_dir = HI_RAW_DIR / "llamalens_hindi"
    out_dir = HI_PROCESSED_DIR / "llamalens_hindi"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {}
    stats: Dict[str, Any] = {
        "dataset": "QCRI/LlamaLens-Hindi (fake-news subset)",
        "source": "https://huggingface.co/datasets/QCRI/LlamaLens-Hindi",
        "license": "CC-BY-NC-SA-4.0",
        "label_mapping": {"0": "Real", "1": "Fake"},
        "boilerplate_audit_note": (
            "Manual inspection revealed BBC-style news articles ('Real') paired with "
            "fact-check/debunk articles ('Fake'). Scraping boilerplate is stripped, "
            "and headline-only + top-weight audits are reported to expose dataset shortcuts."
        ),
        "splits": {},
    }

    for split_name, fname in [("train", "train.json"), ("valid", "dev.json"), ("test", "test.json")]:
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        records = json.loads(path.read_text(encoding="utf-8"))
        raw_count = len(records)

        rows = []
        skipped_bad_label = 0
        for rec in records:
            out_lbl = str(rec.get("output", "")).strip().lower()
            if out_lbl not in ("fake", "real"):
                skipped_bad_label += 1
                continue
            raw_txt = str(rec.get("input", "")).strip()
            if len(raw_txt) < 20:
                continue
            cleaned_full = _strip_boilerplate(raw_txt)
            headline = _extract_headline(raw_txt)
            rows.append({
                "id": str(rec.get("id", "")),
                "text": cleaned_full[:4000],  # cap extreme lengths for RAM efficiency on 8 GB M1
                "headline": headline,
                "clean_text": clean_hindi_text(cleaned_full[:4000]),
                "clean_headline": clean_hindi_text(headline),
                "orig_label_name": out_lbl,
                "binary_label": 1 if out_lbl == "fake" else 0,
                "dedup_key": normalize_hindi_for_dedup(headline + " " + cleaned_full[:200]),
                "word_count": len(cleaned_full.split()),
                "split": split_name,
            })

        df = pd.DataFrame(rows)
        df = df[df["clean_text"].str.len() >= 5]
        df = df.drop_duplicates(subset=["dedup_key"], keep="first")
        frames[split_name] = df
        stats["splits"][split_name] = {
            "raw_rows": raw_count,
            "skipped_bad_label": skipped_bad_label,
            "after_within_split_dedup": len(df),
        }

    # Cross-split deduplication (train takes priority)
    tr_keys = set(frames["train"]["dedup_key"])
    b_val = len(frames["valid"])
    frames["valid"] = frames["valid"][~frames["valid"]["dedup_key"].isin(tr_keys)].copy()
    val_rm = b_val - len(frames["valid"])

    seen = tr_keys | set(frames["valid"]["dedup_key"])
    b_te = len(frames["test"])
    frames["test"] = frames["test"][~frames["test"]["dedup_key"].isin(seen)].copy()
    te_rm = b_te - len(frames["test"])

    stats["cross_split_overlap_removed"] = {"valid_removed": val_rm, "test_removed": te_rm}

    save_cols = [
        "id", "text", "headline", "clean_text", "clean_headline",
        "orig_label_name", "binary_label", "word_count", "split",
    ]
    for split_name, df in frames.items():
        df[save_cols].to_csv(out_dir / f"{split_name}.csv", index=False)
        vc = df["binary_label"].value_counts().to_dict()
        stats["splits"][split_name].update({
            "final_rows": len(df),
            "binary_class_counts": {str(k): int(v) for k, v in sorted(vc.items())},
            "avg_word_count": round(float(df["word_count"].mean()), 1),
        })

    (out_dir / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return frames["train"], frames["valid"], frames["test"], stats


def _make_hindi_vectorizer(max_word: int = 12000, max_char: int = 8000) -> FeatureUnion:
    """
    Hybrid word + character n-gram TF-IDF vectorizer:
      - Word tokens (1,2) preserve Devanagari words using Unicode-safe regex!
        (sklearn's default token_pattern strips single-char Devanagari matras!)
      - Char_wb (3,5) handles Hindi morphological variants AND Hinglish typos!
    """
    word_vec = TfidfVectorizer(
        token_pattern=r"[\u0900-\u097Fa-zA-Z0-9]{2,}",
        ngram_range=(1, 2),
        max_features=max_word,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=max_char,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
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


def _train_suite(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame, text_col: str, label: str):
    X_tr = train_df[text_col].fillna("").astype(str).tolist()
    y_tr = train_df["binary_label"].astype(int).to_numpy()
    X_va = valid_df[text_col].fillna("").astype(str).tolist()
    y_va = valid_df["binary_label"].astype(int).to_numpy()
    X_te = test_df[text_col].fillna("").astype(str).tolist()
    y_te = test_df["binary_label"].astype(int).to_numpy()

    vec = _make_hindi_vectorizer()
    X_tr_v = vec.fit_transform(X_tr)
    X_va_v = vec.transform(X_va)
    X_te_v = vec.transform(X_te)

    # Compact SVD for tree boosters
    svd = TruncatedSVD(n_components=96, random_state=42)
    X_tr_s = svd.fit_transform(X_tr_v)
    X_va_s = svd.transform(X_va_v)
    X_te_s = svd.transform(X_te_v)

    models = [
        ("Logistic Regression", "tfidf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("Multinomial Naive Bayes", "tfidf", MultinomialNB(alpha=0.5)),
        ("Linear SVM (Calibrated)", "tfidf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ("Decision Tree", "tfidf", DecisionTreeClassifier(max_depth=18, min_samples_leaf=5, class_weight="balanced", random_state=42)),
        ("Random Forest", "tfidf", RandomForestClassifier(n_estimators=150, max_depth=30, class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
        ("K-Nearest Neighbors", "tfidf", KNeighborsClassifier(n_neighbors=11, metric="cosine", weights="distance", n_jobs=-1)),
        ("Gradient Boosting (SVD)", "svd", GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)),
    ]
    if _HAS_XGB:
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        models.append((
            "XGBoost (SVD)", "svd",
            XGBClassifier(
                n_estimators=180, learning_rate=0.06, max_depth=5, subsample=0.85,
                colsample_bytree=0.85, scale_pos_weight=spw, eval_metric="logloss",
                random_state=42, n_jobs=-1, tree_method="hist",
            ),
        ))

    print(f"\n{'='*72}\nHindi Evaluation [{label}] (train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)})\n{'='*72}")
    results, fitted = [], {}
    for name, mode, est in models:
        t0 = time.perf_counter()
        Xtr, Xva, Xte = (X_tr_v, X_va_v, X_te_v) if mode == "tfidf" else (X_tr_s, X_va_s, X_te_s)
        est.fit(Xtr, y_tr)
        sec = round(time.perf_counter() - t0, 2)
        va_p = est.predict_proba(Xva)[:, 1]
        te_p = est.predict_proba(Xte)[:, 1]
        va_m = _metrics(y_va, (va_p >= 0.5).astype(int), va_p)
        te_m = _metrics(y_te, (te_p >= 0.5).astype(int), te_p)
        results.append({"model_name": name, "features": mode, "fit_seconds": sec, "valid": va_m, "test": te_m})
        fitted[name] = (mode, est, te_p)
        print(f"  {name:<26} | Val-F1={va_m['f1_macro']:.4f} | Test Acc={te_m['accuracy']:.4f}  F1-macro={te_m['f1_macro']:.4f}  ROC-AUC={te_m['roc_auc']:.4f}  Brier={te_m['brier_score']:.4f} ({sec}s)")

    return vec, svd, results, fitted, y_te


def _audit_top_shortcut_words(vec: FeatureUnion, lr_est: LogisticRegression, top_k: int = 12) -> Dict[str, List[dict]]:
    """Expose strongest Hindi words driving Fake vs Real to audit for style/boilerplate shortcuts."""
    word_vec = vec.transformer_list[0][1]
    w_names = list(word_vec.get_feature_names_out())
    coefs = lr_est.coef_[0][:len(w_names)]
    pos_idx = np.argsort(coefs)[::-1][:top_k]
    neg_idx = np.argsort(coefs)[:top_k]
    return {
        "top_fake_leaning_words": [{"word": w_names[i], "weight": round(float(coefs[i]), 4)} for i in pos_idx],
        "top_real_leaning_words": [{"word": w_names[i], "weight": round(float(coefs[i]), 4)} for i in neg_idx],
    }


def main() -> None:
    print("[phase3] Preparing QCRI/LlamaLens-Hindi (fake-news)...")
    train_df, valid_df, test_df, stats = prepare_llamalens_hindi()
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # 1. Train & compare all 8 models on FULL cleaned article text
    vec_full, svd_full, res_full, fit_full, y_te = _train_suite(
        train_df, valid_df, test_df, text_col="clean_text", label="FULL ARTICLE"
    )

    # 2. Shortcut audit: train Logistic Regression on HEADLINE ONLY (no article body boilerplate!)
    vec_hl, _, res_hl, fit_hl, _ = _train_suite(
        train_df, valid_df, test_df, text_col="clean_headline", label="HEADLINE ONLY (shortcut audit)"
    )

    # Audit strongest lexical cues from Logistic Regression on BOTH full article and headline
    shortcut_full = _audit_top_shortcut_words(vec_full, fit_full["Logistic Regression"][1])
    shortcut_hl = _audit_top_shortcut_words(vec_hl, fit_hl["Logistic Regression"][1])

    # Choose best HEADLINE-ONLY or FULL model? For real news verification, save the best
    # calibrated HEADLINE model AND the FULL model clearly documented — let's save
    # calibrated Logistic Regression (headline) as `hindi_headline` and best full model as `hindi_best_model`!
    best_full = max(res_full, key=lambda r: (r["valid"]["f1_macro"], r["valid"]["roc_auc"]))
    best_name = best_full["model_name"]
    best_mode, best_est, best_te_p = fit_full[best_name]
    if "Calibrated" not in best_name:
        X_tr_f = vec_full.transform(train_df["clean_text"].fillna("").astype(str).tolist())
        if best_mode == "svd":
            X_tr_f = svd_full.transform(X_tr_f)
        cal_est = CalibratedClassifierCV(best_est, method="sigmoid", cv=3)
        cal_est.fit(X_tr_f, train_df["binary_label"].astype(int).to_numpy())
        final_est = cal_est
    else:
        final_est = best_est

    if best_mode == "tfidf":
        full_pipe = Pipeline([("features", vec_full), ("clf", final_est)])
    else:
        full_pipe = Pipeline([("features", vec_full), ("svd", svd_full), ("clf", final_est)])

    model_path = MODELS_DIR / "hindi_best_model.joblib"
    joblib.dump(full_pipe, model_path)

    # Also save headline-only Logistic Regression model for short Hindi claims/headlines
    hl_cal = CalibratedClassifierCV(fit_hl["Logistic Regression"][1], method="sigmoid", cv=3)
    hl_cal.fit(
        vec_hl.transform(train_df["clean_headline"].fillna("").astype(str).tolist()),
        train_df["binary_label"].astype(int).to_numpy(),
    )
    hl_pipe = Pipeline([("features", vec_hl), ("clf", hl_cal)])
    joblib.dump(hl_pipe, MODELS_DIR / "hindi_headline_model.joblib")

    final_test_p = full_pipe.predict_proba(test_df["clean_text"].fillna("").astype(str).tolist())[:, 1]
    final_metrics = _metrics(y_te, (final_test_p >= 0.5).astype(int), final_test_p)

    # Save metadata
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "version": f"hindi_v1_{ts}",
        "dataset": "llamalens_hindi",
        "license": "CC-BY-NC-SA-4.0",
        "trained_at_utc": ts,
        "selected_model": best_name,
        "feature_mode": f"hybrid_word_char_tfidf ({best_mode})",
        "calibrated": True,
        "decision_threshold": 0.50,
        "uncertainty_band": [0.40, 0.60],
        "label_names": {
            "0": "Real Hindi News Pattern",
            "1": "Fake / Fact-Check Pattern (see domain caveat!)",
        },
        "domain_caveat": (
            "LlamaLens-Hindi 'fake-news' labels fact-check/debunk articles as Fake and "
            "regular news articles as Real. High test accuracy therefore partly reflects "
            "debunking style cues (e.g. 'दावा', 'हक़ीक़त', 'वायरल'). Always pair with real fact-checking!"
        ),
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "test_samples": len(test_df),
        "final_test_metrics": final_metrics,
        "shortcut_audit_full": shortcut_full,
        "shortcut_audit_headline": shortcut_hl,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "comparison_full": res_full,
        "comparison_headline": res_hl,
    }
    (MODELS_DIR / "hindi_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save leaderboards & comparison charts
    pd.DataFrame([{
        "model": r["model_name"], "features": r["features"],
        "val_f1_macro": r["valid"]["f1_macro"],
        "test_accuracy": r["test"]["accuracy"],
        "test_precision_fake": r["test"]["precision_fake"],
        "test_recall_fake": r["test"]["recall_fake"],
        "test_f1_macro": r["test"]["f1_macro"],
        "test_roc_auc": r["test"]["roc_auc"],
        "test_brier": r["test"]["brier_score"],
        "fit_seconds": r["fit_seconds"],
    } for r in res_full]).sort_values("test_f1_macro", ascending=False).to_csv(
        REPORTS_P3 / "hindi_full_leaderboard.csv", index=False
    )

    pd.DataFrame([{
        "model": r["model_name"], "features": r["features"],
        "val_f1_macro": r["valid"]["f1_macro"],
        "test_accuracy": r["test"]["accuracy"],
        "test_f1_macro": r["test"]["f1_macro"],
        "test_roc_auc": r["test"]["roc_auc"],
        "fit_seconds": r["fit_seconds"],
    } for r in res_hl]).sort_values("test_f1_macro", ascending=False).to_csv(
        REPORTS_P3 / "hindi_headline_leaderboard.csv", index=False
    )

    # Separate EN vs HI comparison table (NEVER silently merged!)
    liar_meta = json.loads((MODELS_DIR / "liar2_metadata.json").read_text())
    fnn_meta = json.loads((MODELS_DIR / "fakenewsnet_metadata.json").read_text())
    lang_comp = pd.DataFrame([
        {
            "language": "English (LIAR2 claims)",
            "model": liar_meta["selected_model"],
            "test_samples": liar_meta["test_samples"],
            "accuracy": liar_meta["final_test_metrics"]["accuracy"],
            "f1_macro": liar_meta["final_test_metrics"]["f1_macro"],
            "roc_auc": liar_meta["final_test_metrics"]["roc_auc"],
            "note": "No leaky columns; includes borderline labels",
        },
        {
            "language": "English (FakeNewsNet headlines)",
            "model": fnn_meta["selected_model"],
            "test_samples": fnn_meta["test_samples"],
            "accuracy": fnn_meta["threshold_tuning"]["test_at_tuned_threshold"]["accuracy"],
            "f1_macro": fnn_meta["threshold_tuning"]["test_at_tuned_threshold"]["f1_macro"],
            "roc_auc": fnn_meta["final_test_metrics"]["roc_auc"],
            "note": "Unseen-publisher split, tuned thr=0.38",
        },
        {
            "language": "Hindi (LlamaLens full articles)",
            "model": best_name,
            "test_samples": len(test_df),
            "accuracy": final_metrics["accuracy"],
            "f1_macro": final_metrics["f1_macro"],
            "roc_auc": final_metrics["roc_auc"],
            "note": "Watch style-cue shortcuts (see audit!)",
        },
        {
            "language": "Hindi (LlamaLens headlines only)",
            "model": "Logistic Regression",
            "test_samples": len(test_df),
            "accuracy": next(r for r in res_hl if r["model_name"] == "Logistic Regression")["test"]["accuracy"],
            "f1_macro": next(r for r in res_hl if r["model_name"] == "Logistic Regression")["test"]["f1_macro"],
            "roc_auc": next(r for r in res_hl if r["model_name"] == "Logistic Regression")["test"]["roc_auc"],
            "note": "Harder shortcut-reduced test",
        },
    ])
    lang_comp.to_csv(REPORTS_P3 / "english_vs_hindi_comparison.csv", index=False)

    # Plot: Confusion Matrix + Full vs Headline Comparison + EN vs HI bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    cm = confusion_matrix(y_te, (final_test_p >= 0.5).astype(int), labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Pred Real", "Pred Fake"], yticklabels=["Actual Real", "Actual Fake"])
    axes[0].set_title(f"Hindi Full-Article CM\n({best_name})")

    for m_name, (_, _, te_p) in fit_full.items():
        fpr, tpr, _ = roc_curve(y_te, te_p)
        axes[1].plot(fpr, tpr, label=f"{m_name} ({roc_auc_score(y_te, te_p):.3f})", linewidth=1.4)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.9)
    axes[1].set_title("Hindi ROC Curves (Full Article)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=7, loc="lower right")

    plot_lang = lang_comp.melt(id_vars="language", value_vars=["accuracy", "f1_macro", "roc_auc"],
                               var_name="metric", value_name="score")
    sns.barplot(data=plot_lang, y="language", x="score", hue="metric", ax=axes[2], orient="h")
    axes[2].set_xlim(0.45, 1.02)
    axes[2].set_title("Separate EN vs HI Performance\n(Not Blended!)")
    axes[2].set_ylabel("")
    axes[2].legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    fig.savefig(REPORTS_P3 / "hindi_and_multilingual_evaluation.png", dpi=150)
    plt.close(fig)

    (REPORTS_P3 / "hindi_classification_report.txt").write_text(
        f"Dataset: QCRI/LlamaLens-Hindi (fake-news)\nModel: {best_name}\n\n" +
        classification_report(y_te, (final_test_p >= 0.5).astype(int),
                              target_names=["Class 0 (Real)", "Class 1 (Fake/Fact-Check)"], digits=4),
        encoding="utf-8",
    )

    print("\n=== ENGLISH vs HINDI SEPARATE COMPARISON ===")
    print(lang_comp.to_string(index=False))
    print("\n=== SHORTCUT AUDIT (Top Hindi Fake-leaning words) ===")
    print([w["word"] for w in shortcut_full["top_fake_leaning_words"][:10]])
    print("[phase3] Saved models & reports cleanly!")


if __name__ == "__main__":
    main()
