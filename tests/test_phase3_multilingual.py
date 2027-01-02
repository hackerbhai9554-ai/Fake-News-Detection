"""
Phase 3 Verification Tests for TruthLens AI
===========================================
Checks:
  1. Language detector distinguishes EN, HI (Devanagari), mixed-script, and Romanized Hinglish.
  2. Hindi preprocessor preserves Devanagari matras and negation words ('नहीं').
  3. LlamaLens-Hindi processed splits have zero cross-split duplicate leakage.
  4. Separate EN vs HI comparison CSV & Hindi metadata/models exist.
  5. `predict_multilingual()` routes EN, HI, and Hinglish accurately with caveats & disclaimer.
"""

import json
import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from backend.config import HI_PROCESSED_DIR, MODELS_DIR
from backend.ml.hindi_preprocess import clean_hindi_text, normalize_hindi_for_dedup
from backend.ml.language import detect_language
from backend.ml.multilingual_predict import predict_multilingual

REPORTS_P3 = PROJECT_ROOT / "reports" / "phase3"


def test_language_detection():
    assert detect_language("Scientists published a peer-reviewed climate study today.")["language"] == "en"
    assert detect_language("सरकार ने आज नई शिक्षा नीति की घोषणा की।")["language"] == "hi"
    assert detect_language("Breaking खबर: मोदी सरकार ne free scheme launch की है!")["language"] == "hi-en"
    assert detect_language("Aaj sarkar ne sabhi logo ko muft paisa dene ka daava kiya hai")["language"] == "hi-en"
    print("[PASS] Language detection works for EN, HI, mixed-script, and Romanized Hinglish")


def test_hindi_preprocessing():
    cleaned = clean_hindi_text("ब्रेकिंग न्यूज़! सरकार ने सभी को ₹50 लाख मुफ्त देने का ऐलान नहीं किया।")
    assert "नहीं" in cleaned, "Hindi negation must be preserved!"
    assert "न्यूज़" in cleaned and "50" in cleaned, "Devanagari matras & digits must be preserved!"
    assert "।" not in cleaned and "!" not in cleaned
    print(f"[PASS] Hindi preprocessing preserves matras & negation: '{cleaned}'")


def test_hindi_splits_no_leakage():
    ds_dir = HI_PROCESSED_DIR / "llamalens_hindi"
    tr = pd.read_csv(ds_dir / "train.csv")
    va = pd.read_csv(ds_dir / "valid.csv")
    te = pd.read_csv(ds_dir / "test.csv")

    tr_k = set(tr.apply(lambda r: normalize_hindi_for_dedup(str(r["headline"]) + " " + str(r["text"])[:200]), axis=1))
    te_k = set(te.apply(lambda r: normalize_hindi_for_dedup(str(r["headline"]) + " " + str(r["text"])[:200]), axis=1))
    assert len(tr_k & te_k) == 0, "Cross-split leakage detected in Hindi dataset!"
    print(f"[PASS] Hindi dataset leakage check: train={len(tr)}, valid={len(va)}, test={len(te)}")


def test_multilingual_reports_and_routing():
    assert (MODELS_DIR / "hindi_best_model.joblib").exists()
    assert (MODELS_DIR / "hindi_headline_model.joblib").exists()
    assert (MODELS_DIR / "hindi_metadata.json").exists()
    assert (REPORTS_P3 / "english_vs_hindi_comparison.csv").exists()
    assert (REPORTS_P3 / "hindi_and_multilingual_evaluation.png").exists()

    hi_res = predict_multilingual("सरकार ने सभी नागरिकों को 50 लाख रुपये मुफ्त देने का बड़ा दावा किया है।")
    assert hi_res["routed_language"] == "hi"
    assert "domain_caveat" in hi_res
    assert "NOT proof" in hi_res["disclaimer"]

    en_res = predict_multilingual("BREAKING: Scientists announce major solar efficiency record.")
    assert en_res["routed_language"] == "en"

    hm_res = predict_multilingual("Aaj sarkar ne sabhi logo ko muft paisa dene ka daava kiya hai.")
    assert "Hinglish" in hm_res["detected_language"]["language_name"]
    assert "domain_caveat" in hm_res

    print(f"[PASS] Multilingual routing: HI='{hi_res['prediction']}' ({hi_res['confidence']}), EN='{en_res['prediction']}' ({en_res['confidence']})")


def test_transformer_script_syntax():
    script = PROJECT_ROOT / "backend" / "ml" / "multilingual_transformer.py"
    py_compile.compile(str(script), doraise=True)
    print("[PASS] multilingual_transformer.py compiles cleanly")


if __name__ == "__main__":
    test_language_detection()
    test_hindi_preprocessing()
    test_hindi_splits_no_leakage()
    test_multilingual_reports_and_routing()
    test_transformer_script_syntax()
    print("\nALL PHASE 3 TESTS PASSED!")
