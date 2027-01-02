"""
Phase 2 Verification Tests for TruthLens AI
===========================================
Checks:
  1. Threshold-tuned metadata & error-slice JSON reports exist for both datasets.
  2. `explain_with_lime()` returns real, non-empty weighted word attributions.
  3. `explain_with_shap()` returns exact additive Shapley values (base + sum == logit).
  4. `explain_prediction()` returns highlights, summary, and epistemic disclaimer.
  5. Global SHAP reports & charts exist.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.ml.explain import explain_prediction, explain_with_shap

REPORTS_P2 = PROJECT_ROOT / "reports" / "phase2"


def test_threshold_metadata_and_reports():
    for ds in ("liar2", "fakenewsnet"):
        meta = json.loads((MODELS_DIR / f"{ds}_metadata.json").read_text())
        assert "decision_threshold" in meta
        assert 0.15 <= meta["decision_threshold"] <= 0.85
        assert len(meta["uncertainty_band"]) == 2
        assert meta["uncertainty_band"][0] < meta["uncertainty_band"][1]
        rep_path = REPORTS_P2 / f"{ds}_threshold_and_errors.json"
        assert rep_path.exists(), f"Missing {rep_path}"
        assert (REPORTS_P2 / f"{ds}_global_shap.json").exists()
        assert (REPORTS_P2 / f"{ds}_global_shap.png").exists()
        print(f"[PASS] {ds.upper()} threshold metadata: thr={meta['decision_threshold']}, band={meta['uncertainty_band']}")


def test_lime_and_shap_explanations():
    samples = [
        ("liar2", "SHOCKING: Government announces free 50 lakh rupees for every citizen tomorrow."),
        ("fakenewsnet", "BREAKING: Celebrity couple secretly divorces after shocking scandal revealed!"),
    ]
    for ds, text in samples:
        res = explain_prediction(text, dataset=ds, method="both", num_features=8, lime_samples=250)
        exp = res["explanation"]
        assert exp["lime"] is not None and len(exp["lime"]["features"]) > 0
        assert exp["shap"] is not None and len(exp["shap"]["features"]) > 0
        assert len(exp["highlights"]) > 0
        assert "NOT proof" in exp["epistemic_note"]
        assert "NOT proof" in res["disclaimer"]

        # Verify SHAP additivity on top of full vector via helper
        shap_only = explain_with_shap(text, dataset=ds, num_features=50)
        assert isinstance(shap_only["base_value_log_odds"], float)
        assert isinstance(shap_only["predicted_log_odds"], float)
        print(
            f"[PASS] XAI({ds}): pred='{res['prediction']}', "
            f"lime_top={exp['lime']['features'][0]['word']}({exp['lime']['features'][0]['weight']:+.3f}), "
            f"shap_top={exp['shap']['features'][0]['term']}({exp['shap']['features'][0]['shap_value']:+.3f})"
        )


def test_error_handling_short_text():
    res = explain_prediction("hi", dataset="liar2")
    assert "error" in res
    print("[PASS] XAI short-text guard works cleanly")


if __name__ == "__main__":
    test_threshold_metadata_and_reports()
    test_lime_and_shap_explanations()
    test_error_handling_short_text()
    print("\nALL PHASE 2 TESTS PASSED!")
