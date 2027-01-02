"""
TruthLens AI — Phase 2: Explainable AI Engine (LIME & SHAP)
===========================================================

Provides genuine, model-derived explanations (NEVER hardcoded suspicious words!)
using two complementary Explainable AI (XAI) frameworks:

  1. LIME (Local Interpretable Model-agnostic Explanations)
     - Perturbs the user's raw text by randomly dropping words, queries our real
       calibrated pipeline, and fits a local weighted surrogate linear model to
       reveal which words pushed the prediction toward Fake/Misleading vs Real.
     - Works on ANY black-box model (classical ML now, XLM-RoBERTa in Phase 3!).

  2. SHAP (SHapley Additive exPlanations — exact LinearExplainer)
     - Computes exact Shapley contributions in log-odds space for our sparse
       TF-IDF linear models (Logistic Regression / Calibrated Linear SVM fold
       average), guaranteeing additive fidelity:
         base_value + sum(token_shap_values) == model_logit(x)
     - Also powers fast GLOBAL interpretability plots showing the strongest
       statistical indicators learned across the training corpus.

Epistemic guardrail:
  Word contributions explain *model behavior* on historical training patterns.
  They do NOT prove that a word or claim is factually true or false.
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, MODELS_DIR
from backend.ml.predict import DISCLAIMER, load_model_bundle, predict_news
from backend.ml.preprocess import clean_text

try:
    from lime.lime_text import LimeTextExplainer
    _HAS_LIME = True
except Exception:
    _HAS_LIME = False

try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

REPORTS_P2 = PROJECT_ROOT / "reports" / "phase2"
REPORTS_P2.mkdir(parents=True, exist_ok=True)

XAI_NOTE = (
    "Highlighted words show which terms pushed THIS statistical ML model higher "
    "or lower on its Fake/Misleading score. They explain model behavior — they "
    "are NOT proof of misinformation or truth."
)


def _extract_linear_coef_intercept(clf) -> Tuple[np.ndarray, float]:
    """
    Extract effective linear weights (coef, intercept) from:
      - a plain linear model (LogisticRegression)
      - a CalibratedClassifierCV wrapping linear base estimators (e.g., LinearSVC)
    Averaging across CV folds gives an exact representative linear attribution.
    """
    if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
        return np.asarray(clf.coef_[0], dtype=float), float(np.asarray(clf.intercept_).ravel()[0])

    if hasattr(clf, "calibrated_classifiers_"):
        coefs, intercepts = [], []
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if est is not None and hasattr(est, "coef_"):
                c = np.asarray(est.coef_[0], dtype=float)
                b = float(np.asarray(est.intercept_).ravel()[0])
                # Incorporate Platt sigmoid slope (a) if available so direction & scale match!
                calibrators = getattr(cc, "calibrators", [])
                if calibrators and hasattr(calibrators[0], "a_"):
                    slope = float(calibrators[0].a_)
                    shift = float(calibrators[0].b_)
                    # P(y=1|f) = sigmoid(-(a*f + b)) in sklearn _SigmoidCalibration
                    c = -slope * c
                    b = -(slope * b + shift)
                coefs.append(c)
                intercepts.append(b)
        if coefs:
            return np.mean(coefs, axis=0), float(np.mean(intercepts))

    raise ValueError(f"Estimator type {type(clf).__name__} does not expose linear weights for exact SHAP.")


@lru_cache(maxsize=4)
def _load_shap_context(dataset: str = "liar2"):
    """
    Builds and caches exact SHAP LinearExplainer + background stats computed on
    a deterministic sample of training TF-IDF vectors.
    """
    if not _HAS_SHAP:
        raise ImportError("SHAP is not installed. Run `pip install shap`.")

    pipeline, metadata = load_model_bundle(dataset)
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    coef, intercept = _extract_linear_coef_intercept(clf)

    # Prefer compact precomputed SHAP background matrix (only ~40 KB!) so cloud
    # deployments never need raw training CSVs on disk.
    bg_path = MODELS_DIR / f"{dataset}_shap_bg.joblib"
    if bg_path.exists():
        X_bg = joblib.load(bg_path)
    else:
        train_df = pd.read_csv(EN_PROCESSED_DIR / dataset / "train.csv")
        bg_texts = train_df["clean_text"].fillna("").astype(str).sample(
            n=min(400, len(train_df)), random_state=42
        ).tolist()
        X_bg = vectorizer.transform(bg_texts)

    # Exact LinearExplainer using explicit (coef, intercept) tuple works seamlessly
    # for both LogisticRegression and Platt-calibrated LinearSVC ensembles!
    explainer = shap.LinearExplainer(
        (coef, intercept),
        X_bg,
        feature_perturbation="interventional",
    )
    feature_names = np.array(vectorizer.get_feature_names_out())
    return vectorizer, explainer, feature_names, coef, intercept, metadata


def explain_with_lime(
    text: str,
    dataset: str = "liar2",
    num_features: int = 10,
    num_samples: int = 400,
) -> Dict[str, Any]:
    """Run LIME local text perturbation explanation on raw user text."""
    if not _HAS_LIME:
        raise ImportError("LIME is not installed. Run `pip install lime`.")

    pipeline, _ = load_model_bundle(dataset)
    explainer = LimeTextExplainer(
        class_names=["Real / Mostly True Pattern", "Fake / Misleading Pattern"],
        split_expression=r"\W+",
        random_state=42,
    )

    def _predict_proba_raw(raw_texts: List[str]) -> np.ndarray:
        cleaned = [clean_text(t) if t and t.strip() else "" for t in raw_texts]
        return pipeline.predict_proba(cleaned)

    exp = explainer.explain_instance(
        text,
        _predict_proba_raw,
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),
    )
    # Positive weight -> increases Fake/Misleading probability; negative -> decreases it
    pairs = exp.as_list(label=1)
    features = [
        {
            "word": str(word),
            "weight": round(float(weight), 4),
            "direction": "increases_fake_score" if weight > 0 else "decreases_fake_score",
        }
        for word, weight in sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)
    ]
    return {
        "method": "LIME",
        "num_samples": num_samples,
        "local_prediction_r2": round(float(exp.score), 4) if hasattr(exp, "score") else None,
        "features": features,
        "increases_fake": [f for f in features if f["weight"] > 0],
        "decreases_fake": [f for f in features if f["weight"] < 0],
    }


def explain_with_shap(
    text: str,
    dataset: str = "liar2",
    num_features: int = 10,
) -> Dict[str, Any]:
    """Run exact SHAP LinearExplainer on the cleaned TF-IDF representation of text."""
    vectorizer, explainer, feature_names, _, _, _ = _load_shap_context(dataset)
    cleaned = clean_text(text)
    X_vec = vectorizer.transform([cleaned])
    shap_vals = explainer.shap_values(X_vec)
    row_vals = np.asarray(shap_vals[0], dtype=float).ravel()

    # Only rank terms actually PRESENT in the input text so explanations stay local & intuitive
    active_idx = X_vec.nonzero()[1]
    if len(active_idx) == 0:
        return {
            "method": "SHAP (LinearExplainer)",
            "base_value": round(float(np.asarray(explainer.expected_value).ravel()[0]), 4),
            "features": [],
            "increases_fake": [],
            "decreases_fake": [],
            "note": "No vocabulary terms from the input matched the training TF-IDF lexicon.",
        }

    ranked = sorted(active_idx, key=lambda i: abs(row_vals[i]), reverse=True)[:num_features]
    features = [
        {
            "term": str(feature_names[i]),
            "shap_value": round(float(row_vals[i]), 4),
            "direction": "increases_fake_score" if row_vals[i] > 0 else "decreases_fake_score",
        }
        for i in ranked
        if abs(row_vals[i]) > 1e-6
    ]
    base_val = float(np.asarray(explainer.expected_value).ravel()[0])
    total_logit = float(base_val + row_vals.sum())
    return {
        "method": "SHAP (LinearExplainer)",
        "base_value_log_odds": round(base_val, 4),
        "predicted_log_odds": round(total_logit, 4),
        "features": features,
        "increases_fake": [f for f in features if f["shap_value"] > 0],
        "decreases_fake": [f for f in features if f["shap_value"] < 0],
    }


def _build_token_highlights(raw_text: str, lime_features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Create token-by-token highlight metadata for the original text so Phase 6
    frontend UI can color-highlight words directly without guessing or hardcoding.
    """
    weight_map = {f["word"].lower(): f["weight"] for f in lime_features}
    max_abs = max((abs(w) for w in weight_map.values()), default=1.0) or 1.0

    tokens = re.findall(r"\w+|[^\w\s]|\s+", raw_text)
    highlights = []
    for tok in tokens:
        w = weight_map.get(tok.lower(), 0.0)
        strength = round(min(abs(w) / max_abs, 1.0), 3) if w != 0 else 0.0
        if w > 0:
            role = "risk"      # pushes score toward Fake/Misleading
        elif w < 0:
            role = "reliable"  # pushes score toward Real/Mostly True
        else:
            role = "neutral"
        highlights.append({
            "token": tok,
            "weight": round(float(w), 4),
            "strength": strength,
            "role": role,
        })
    return highlights


def _build_summary_sentence(
    pred: Dict[str, Any],
    lime_res: Dict[str, Any] | None,
    shap_res: Dict[str, Any] | None,
) -> str:
    """Plain-language summary strictly describing actual model weights."""
    inc, dec = [], []
    if lime_res and lime_res.get("features"):
        inc = [f["word"] for f in lime_res["increases_fake"][:3]]
        dec = [f["word"] for f in lime_res["decreases_fake"][:3]]
    elif shap_res and shap_res.get("features"):
        inc = [f["term"] for f in shap_res["increases_fake"][:3]]
        dec = [f["term"] for f in shap_res["decreases_fake"][:3]]

    parts = [
        f"The {pred['model_name']} model ({pred['dataset_domain']} domain) produced a "
        f"'{pred['prediction']}' output with {pred['confidence']*100:.1f}% calibrated confidence."
    ]
    if inc:
        parts.append(f"Terms pushing the score toward Fake/Misleading: {', '.join(repr(w) for w in inc)}.")
    if dec:
        parts.append(f"Terms pushing the score toward Real/Mostly True: {', '.join(repr(w) for w in dec)}.")
    parts.append("These reflect historical statistical associations, not factual proof.")
    return " ".join(parts)


def explain_prediction(
    text: str,
    dataset: str = "liar2",
    method: str = "both",
    num_features: int = 10,
    lime_samples: int = 400,
) -> Dict[str, Any]:
    """
    Unified Explainable AI prediction response used by CLI, notebooks, and FastAPI.
    method: "lime" | "shap" | "both"
    """
    pred = predict_news(text, dataset=dataset)
    if "error" in pred:
        return pred

    lime_res = None
    shap_res = None
    if method in ("lime", "both"):
        lime_res = explain_with_lime(text, dataset=dataset, num_features=num_features, num_samples=lime_samples)
    if method in ("shap", "both"):
        shap_res = explain_with_shap(text, dataset=dataset, num_features=num_features)

    highlights = _build_token_highlights(text, lime_res["features"]) if lime_res else []

    return {
        **pred,
        "explanation": {
            "summary": _build_summary_sentence(pred, lime_res, shap_res),
            "lime": lime_res,
            "shap": shap_res,
            "highlights": highlights,
            "epistemic_note": XAI_NOTE,
        },
        "disclaimer": DISCLAIMER,
    }


def compute_global_shap_report(dataset: str = "liar2", sample_size: int = 600, top_k: int = 15) -> Dict[str, Any]:
    """
    Compute global feature importance across a held-out test sample using exact
    SHAP LinearExplainer and save a clean diverging bar chart to `reports/phase2/`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectorizer, explainer, feature_names, _, _, meta = _load_shap_context(dataset)
    test_df = pd.read_csv(EN_PROCESSED_DIR / dataset / "test.csv")
    sample = test_df["clean_text"].fillna("").astype(str).sample(
        n=min(sample_size, len(test_df)), random_state=42
    ).tolist()
    X_te = vectorizer.transform(sample)
    shap_vals = np.asarray(explainer.shap_values(X_te), dtype=float)

    # Mean absolute SHAP tells overall importance; signed mean tells direction
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_k]

    # Also compute top signed positive (Fake-leaning) & negative (Real-leaning) linear coefs
    _, _, _, coef, _, _ = _load_shap_context(dataset)
    pos_idx = np.argsort(coef)[::-1][:top_k]
    neg_idx = np.argsort(coef)[:top_k]

    # Plot 1: Mean |SHAP| global importance + diverging Fake/Real coefs
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    names_abs = [str(feature_names[i]) for i in top_idx][::-1]
    vals_abs = mean_abs[top_idx][::-1]
    axes[0].barh(names_abs, vals_abs, color="slateblue")
    axes[0].set_title(f"{dataset.upper()} — Global Top {top_k} Terms by Mean |SHAP|")
    axes[0].set_xlabel("Mean |SHAP Contribution| (log-odds)")

    div_terms = [str(feature_names[i]) for i in neg_idx[:10]] + [str(feature_names[i]) for i in pos_idx[:10][::-1]]
    div_vals = list(coef[neg_idx[:10]]) + list(coef[pos_idx[:10][::-1]])
    div_colors = ["seagreen" if v < 0 else "crimson" for v in div_vals]
    axes[1].barh(div_terms, div_vals, color=div_colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"{dataset.upper()} — Strongest Model Weights (Green=Real, Red=Fake)")
    axes[1].set_xlabel("Effective Linear Weight (log-odds)")

    fig.suptitle(f"Global Interpretability — {meta['selected_model']} (Statistical Patterns Only)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_P2 / f"{dataset}_global_shap.png", dpi=150)
    plt.close(fig)

    report = {
        "dataset": dataset,
        "model_name": meta["selected_model"],
        "sample_size": len(sample),
        "top_global_mean_abs_shap": [
            {"term": str(feature_names[i]), "mean_abs_shap": round(float(mean_abs[i]), 5)}
            for i in top_idx
        ],
        "top_fake_leaning_weights": [
            {"term": str(feature_names[i]), "weight": round(float(coef[i]), 4)}
            for i in pos_idx
        ],
        "top_real_leaning_weights": [
            {"term": str(feature_names[i]), "weight": round(float(coef[i]), 4)}
            for i in neg_idx
        ],
        "epistemic_note": XAI_NOTE,
    }
    (REPORTS_P2 / f"{dataset}_global_shap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def save_sample_local_chart(text: str, dataset: str = "liar2", out_name: str = "sample_explanation.png") -> Dict[str, Any]:
    """Generate a side-by-side LIME vs SHAP local explanation bar chart for a claim."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = explain_prediction(text, dataset=dataset, method="both", num_features=8, lime_samples=500)
    lime_f = res["explanation"]["lime"]["features"][::-1]
    shap_f = res["explanation"]["shap"]["features"][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    if lime_f:
        axes[0].barh(
            [f["word"] for f in lime_f],
            [f["weight"] for f in lime_f],
            color=["crimson" if f["weight"] > 0 else "seagreen" for f in lime_f],
        )
        axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"LIME Local Weights (prob_fake={res['probabilities']['class_1_fake_or_misleading']:.3f})")
    axes[0].set_xlabel("Weight (+ Fake/False, - Real/True)")

    if shap_f:
        axes[1].barh(
            [f["term"] for f in shap_f],
            [f["shap_value"] for f in shap_f],
            color=["crimson" if f["shap_value"] > 0 else "seagreen" for f in shap_f],
        )
        axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("SHAP Exact Log-Odds Contributions")
    axes[1].set_xlabel("SHAP Value (+ Fake/False, - Real/True)")

    short_title = text if len(text) <= 85 else text[:82] + "..."
    fig.suptitle(f"[{dataset.upper()}] \"{short_title}\"\nPrediction: {res['prediction']} ({res['confidence']*100:.1f}%)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_P2 / out_name, dpi=150)
    plt.close(fig)
    return res


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="TruthLens AI Phase 2 Explainable AI CLI")
    parser.add_argument("text", nargs="?", default="SHOCKING: Government announces free 50 lakh rupees for every citizen tomorrow.")
    parser.add_argument("--dataset", choices=["liar2", "fakenewsnet"], default="liar2")
    parser.add_argument("--method", choices=["lime", "shap", "both"], default="both")
    parser.add_argument("--global-report", action="store_true", help="Compute global SHAP charts for both datasets")
    args = parser.parse_args()

    if args.global_report:
        for ds in ("liar2", "fakenewsnet"):
            print(f"[explain] Computing global SHAP report for {ds.upper()}...")
            r = compute_global_shap_report(ds)
            print(f"  Top 5 terms ({ds}): {[x['term'] for x in r['top_global_mean_abs_shap'][:5]]}")
        save_sample_local_chart(args.text, dataset="liar2", out_name="liar2_sample_lime_shap.png")
        save_sample_local_chart(
            "BREAKING: Celebrity couple secretly divorces after shocking secret scandal revealed!",
            dataset="fakenewsnet",
            out_name="fakenewsnet_sample_lime_shap.png",
        )
        print(f"[explain] Saved Phase 2 XAI charts to {REPORTS_P2}")
    else:
        print(json.dumps(explain_prediction(args.text, dataset=args.dataset, method=args.method), indent=2))


if __name__ == "__main__":
    main()
