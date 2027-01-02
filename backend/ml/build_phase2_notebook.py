"""
Generates notebooks/05_explainable_ai.ipynb with real LIME, SHAP,
threshold-tuning, and error-slice analysis cells.
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent.parent
NB_DIR = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = [
        md("""
# TruthLens AI — Notebook 05: Explainable AI (LIME & SHAP) + Deeper Evaluation

In Phase 1 we built calibrated supervised classifiers on **LIAR2** and **FakeNewsNet**.
In Phase 2 we answer two crucial questions:

1. **WHY did the model give this score?**
   - **LIME** perturbs the raw text and fits a local surrogate model (model-agnostic).
   - **SHAP** (`LinearExplainer`) computes exact additive Shapley contributions in log-odds space.
2. **WHERE does the model make mistakes, and how do we tune the decision threshold?**
   - Tune the threshold on **validation only** (never test!) to balance Precision & Recall on imbalanced FakeNewsNet.
   - Slice LIAR2 test accuracy across all **6 original PolitiFact ratings** (`pants-fire` → `true`).

> **Epistemic Rule**: Highlighted words explain *model behavior*, NOT proof of misinformation or truth.
        """),
        code("""
import json
import sys
from pathlib import Path
from IPython.display import Image, display

ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))
REPORTS_P2 = ROOT / "reports" / "phase2"

from backend.ml.explain import explain_prediction

sample_claim = "SHOCKING: Government announces free 50 lakh rupees for every citizen tomorrow."
res = explain_prediction(sample_claim, dataset="liar2", method="both", num_features=8, lime_samples=400)
print("Prediction :", res["prediction"])
print("Confidence :", f"{res['confidence']*100:.1f}% (threshold={res['decision_threshold']}, band={res['uncertainty_band']})")
print("Summary    :", res["explanation"]["summary"])
print("\\nTop LIME words:")
for f in res["explanation"]["lime"]["features"]:
    print(f"  {f['word']:<18} weight={f['weight']:+.4f}  ({f['direction']})")
print("\\nTop SHAP terms:")
for f in res["explanation"]["shap"]["features"]:
    print(f"  {f['term']:<18} shap={f['shap_value']:+.4f}  ({f['direction']})")
        """),
        code("""
# Side-by-side LIME vs SHAP local charts
for img in ("liar2_sample_lime_shap.png", "fakenewsnet_sample_lime_shap.png"):
    print(f"=== {img} ===")
    display(Image(filename=str(REPORTS_P2 / img)))
        """),
        code("""
# Global interpretability via Mean |SHAP| and effective linear weights
for ds in ("liar2", "fakenewsnet"):
    print(f"=== Global SHAP: {ds.upper()} ===")
    display(Image(filename=str(REPORTS_P2 / f"{ds}_global_shap.png")))
        """),
        code("""
# Threshold Tuning (validation-selected) & Error-Slice Analysis
for ds in ("liar2", "fakenewsnet"):
    data = json.loads((REPORTS_P2 / f"{ds}_threshold_and_errors.json").read_text())
    print(f"\\n=== {ds.upper()} Threshold Tuning ===")
    print("  Optimal val threshold:", data["optimal_val_threshold"])
    print("  Test @ 0.50 :", data["test_at_0_50"])
    print("  Test @ tuned:", data["test_at_tuned"])
    print("  Uncertainty :", data["uncertainty_analysis"])
    display(Image(filename=str(REPORTS_P2 / f"{ds}_threshold_tuning.png")))
    display(Image(filename=str(REPORTS_P2 / f"{ds}_error_slices.png")))
        """),
        md("""
### Key Phase 2 Takeaways
- **LIME vs SHAP**: Both reveal *which exact tokens* pushed the statistical score up or down — without a single hardcoded suspicious word list.
- **Validation Threshold Tuning**: Adjusting the decision threshold on imbalanced **FakeNewsNet** recovers Fake recall meaningfully compared to the prior-dominated `0.50` default.
- **Error Slices**: LIAR2 errors concentrate heavily in ambiguous middle labels (`half-true`, `barely-true`), reinforcing why TruthLens AI abstains in its uncertainty band and pairs ML with real fact-checking (Phase 4).

**Next Phase**: Phase 3 — Hindi-English Multilingual Support (`XLM-RoBERTa`, Devanagari preprocessing, TALLIP / LlamaLens / FEVER-Sym-Indic datasets, `06_multilingual_model.ipynb`).
        """),
    ]
    out = NB_DIR / "05_explainable_ai.ipynb"
    nbf.write(nb, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
