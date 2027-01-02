"""
TruthLens AI — Phase 3: Unified Multilingual Predictor (EN / HI / Hinglish)
===========================================================================

Automatically detects the input language (`en`, `hi`, or `hi-en`), routes to
the appropriate calibrated model (NEVER blindly translating Hindi to English!),
applies the exact matching preprocessing pipeline, enforces the uncertainty band,
and attaches domain caveats + epistemic disclaimers.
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
from backend.ml.hindi_preprocess import clean_hindi_text
from backend.ml.language import detect_language
from backend.ml.predict import DISCLAIMER, predict_news


@lru_cache(maxsize=2)
def _load_hindi_bundle(mode: str = "headline"):
    model_file = "hindi_headline_model.joblib" if mode == "headline" else "hindi_best_model.joblib"
    model_path = MODELS_DIR / model_file
    meta_path = MODELS_DIR / "hindi_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Hindi model ({model_file}) not found. Run `python backend/ml/train_multilingual.py` first."
        )
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


def predict_multilingual(
    text: str,
    preferred_language: str = "auto",
    english_domain: str = "liar2",
) -> Dict[str, Any]:
    """
    Unified prediction entrypoint for English, Hindi, and Hinglish text.

    Parameters
    ----------
    text : str
        Raw headline, claim, or article text.
    preferred_language : str
        "auto" (default), "en", or "hi".
    english_domain : str
        "liar2" (political/factual claims) or "fakenewsnet" (news headlines).
    """
    raw = (text or "").strip()
    if len(raw) < 10:
        return {
            "error": "Input text is too short (minimum 10 characters required).",
            "prediction": "Insufficient Text",
            "disclaimer": DISCLAIMER,
        }

    lang_info = detect_language(raw)
    effective_lang = lang_info["language"] if preferred_language == "auto" else preferred_language

    # Route Hindi (or predominantly Devanagari Hinglish) to native Hindi model
    if effective_lang == "hi" or (effective_lang == "hi-en" and lang_info["devanagari_ratio"] >= 0.30):
        mode = "full" if len(raw.split()) >= 45 else "headline"
        pipe, meta = _load_hindi_bundle(mode=mode)
        cleaned = clean_hindi_text(raw)
        if not cleaned:
            return {"error": "No meaningful Hindi tokens remained.", "prediction": "Insufficient Text", "disclaimer": DISCLAIMER}
        proba = pipe.predict_proba([cleaned])[0]
        p_real, p_fake = float(proba[0]), float(proba[1])
        low, high = meta.get("uncertainty_band", [0.40, 0.60])
        if low <= p_fake <= high:
            verdict = "Uncertain — Needs Verification"
            conf = round(max(p_real, p_fake), 4)
            is_uncertain = True
        elif p_fake > high:
            verdict = meta["label_names"]["1"]
            conf = round(p_fake, 4)
            is_uncertain = False
        else:
            verdict = meta["label_names"]["0"]
            conf = round(p_real, 4)
            is_uncertain = False
        return {
            "input_text": raw,
            "cleaned_text": cleaned,
            "detected_language": lang_info,
            "routed_language": "hi",
            "dataset_domain": f"llamalens_hindi ({mode})",
            "model_name": f"{meta['selected_model']} (word+char TF-IDF)" if mode == "full" else "Logistic Regression (word+char TF-IDF)",
            "model_version": meta["version"],
            "calibrated": True,
            "prediction": verdict,
            "is_uncertain": is_uncertain,
            "confidence": conf,
            "probabilities": {
                "class_0_real_or_mostly_true": round(p_real, 4),
                "class_1_fake_or_misleading": round(p_fake, 4),
            },
            "domain_caveat": meta["domain_caveat"],
            "disclaimer": DISCLAIMER,
        }

    # Romanized Hinglish warning: do NOT pretend an English-only model understands Hindi accurately
    if effective_lang == "hi-en":
        res = predict_news(raw, dataset=english_domain)
        res["detected_language"] = lang_info
        res["routed_language"] = "hi-en (fallback to English model)"
        res["domain_caveat"] = (
            "Romanized Hinglish detected (Latin script with Hindi grammar words). "
            "Classical English TF-IDF has limited accuracy on Hinglish — fine-tuning "
            "XLM-RoBERTa (see backend/ml/multilingual_transformer.py) and checking "
            "real fact-check sources is strongly recommended."
        )
        return res

    # Standard English route
    res = predict_news(raw, dataset=english_domain)
    res["detected_language"] = lang_info
    res["routed_language"] = "en"
    return res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--lang", choices=["auto", "en", "hi"], default="auto")
    p.add_argument("--domain", choices=["liar2", "fakenewsnet"], default="liar2")
    a = p.parse_args()
    print(json.dumps(predict_multilingual(a.text, preferred_language=a.lang, english_domain=a.domain), ensure_ascii=False, indent=2))
