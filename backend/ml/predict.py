"""
TruthLens AI — Reusable ML Prediction Module (Phase 1+)
=======================================================

Provides a clean, versioned prediction function used by:
  - CLI smoke tests (Phase 1)
  - Explainable AI / LIME & SHAP wrappers (Phase 2)
  - FastAPI `/api/analyze` endpoint (Phase 5)

Epistemic safeguards built in:
  1. Applies the EXACT same `clean_text()` used during training.
  2. Uses calibrated probabilities (`CalibratedClassifierCV`).
  3. Returns "Uncertain — Needs Verification" when probability lies inside [0.40, 0.60].
  4. Always attaches a disclaimer clarifying that ML prediction ≠ factual proof.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.ml.preprocess import clean_text

UNCERTAINTY_LOW = 0.40
UNCERTAINTY_HIGH = 0.60

DISCLAIMER = (
    "This result is a statistical Machine Learning prediction based on text patterns "
    "in historical training data. It is NOT proof that a claim is true or false. "
    "Always verify with independent fact-checking sources."
)


@lru_cache(maxsize=4)
def load_model_bundle(dataset: str = "liar2"):
    """Load and cache the saved sklearn pipeline and its metadata JSON."""
    model_path = MODELS_DIR / f"{dataset}_best_model.joblib"
    meta_path = MODELS_DIR / f"{dataset}_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Saved model for '{dataset}' not found in {MODELS_DIR}. "
            f"Run `python backend/ml/train.py` first."
        )
    pipeline = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def predict_news(text: str, dataset: str = "liar2") -> Dict[str, Any]:
    """
    Predict statistical misinformation likelihood for a headline or claim.

    Parameters
    ----------
    text : str
        Raw English headline, statement, or news excerpt.
    dataset : str
        Which domain model to use:
          - "liar2"       -> best for short political/factual claims
          - "fakenewsnet" -> best for news article headlines
    """
    raw_text = (text or "").strip()
    if len(raw_text) < 10:
        return {
            "error": "Input text is too short (minimum 10 characters required for analysis).",
            "prediction": "Insufficient Text",
            "disclaimer": DISCLAIMER,
        }

    cleaned = clean_text(raw_text)
    if not cleaned:
        return {
            "error": "No meaningful tokens remained after text preprocessing.",
            "prediction": "Insufficient Text",
            "disclaimer": DISCLAIMER,
        }

    pipeline, metadata = load_model_bundle(dataset)
    proba = pipeline.predict_proba([cleaned])[0]
    prob_real = float(proba[0])
    prob_fake = float(proba[1])

    thr = float(metadata.get("decision_threshold", 0.50))
    low, high = metadata.get("uncertainty_band", [max(0.05, thr - 0.10), min(0.95, thr + 0.10)])
    if low <= prob_fake <= high:
        verdict = "Uncertain — Needs Verification"
        confidence = round(max(prob_fake, prob_real), 4)
        is_uncertain = True
    elif prob_fake > high:
        verdict = metadata["label_names"]["1"]
        confidence = round(prob_fake, 4)
        is_uncertain = False
    else:
        verdict = metadata["label_names"]["0"]
        confidence = round(prob_real, 4)
        is_uncertain = False

    return {
        "input_text": raw_text,
        "cleaned_text": cleaned,
        "dataset_domain": dataset,
        "model_name": metadata["selected_model"],
        "model_version": metadata["version"],
        "calibrated": bool(metadata.get("calibrated", False)),
        "decision_threshold": round(thr, 3),
        "uncertainty_band": [low, high],
        "prediction": verdict,
        "is_uncertain": is_uncertain,
        "confidence": confidence,
        "probabilities": {
            "class_0_real_or_mostly_true": round(prob_real, 4),
            "class_1_fake_or_misleading": round(prob_fake, 4),
        },
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TruthLens AI Phase 1 CLI predictor")
    parser.add_argument("text", help="Headline or claim text to analyze")
    parser.add_argument("--dataset", choices=["liar2", "fakenewsnet"], default="fakenewsnet")
    args = parser.parse_args()
    print(json.dumps(predict_news(args.text, dataset=args.dataset), indent=2))
