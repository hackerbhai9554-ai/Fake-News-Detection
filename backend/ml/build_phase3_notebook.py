"""
Generates notebooks/06_multilingual_model.ipynb documenting:
  - Language detection (English, Hindi Devanagari, Hinglish / Code-Mixed)
  - Devanagari-safe preprocessing & negation preservation
  - QCRI/LlamaLens-Hindi dataset exploration + Clever-Hans shortcut audit
  - Hybrid word + char_wb TF-IDF comparison across 8 supervised models
  - Full-article vs Headline-only comparison
  - Separate EN vs HI evaluation (never silently blended!)
  - Ready-to-run XLM-RoBERTa / DistilBERT fine-tuning guide (Colab T4 / MPS)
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
# TruthLens AI — Notebook 06: Hindi-English Multilingual Support & Shortcut Audit

This notebook evaluates **English**, **Hindi (Devanagari)**, and **Hinglish / Code-Mixed** news separately — **never** assuming translation preserves meaning and **never** blindly blending EN & HI metrics.

### Key Scientific Check in This Notebook
During EDA on `QCRI/LlamaLens-Hindi (fake-news)`, we noticed `Fake` records are often *fact-check/debunk articles* while `Real` records are regular news articles. We therefore:
1. Strip scraping/navigation boilerplate (e.g., BBC Hindi `"छोड़कर ये भी पढ़ें आगे बढ़ें"`).
2. Compare **Full Article** vs **Headline-Only** performance.
3. Audit the **top lexical weights** learned by Logistic Regression to expose style/shortcut cues transparently!
        """),
        code("""
import json
import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))
REPORTS_P3 = ROOT / "reports" / "phase3"

from backend.ml.language import detect_language
from backend.ml.hindi_preprocess import clean_hindi_text
from backend.ml.multilingual_predict import predict_multilingual

tests = [
    "Government announces new education policy for colleges.",
    "सरकार ने सभी नागरिकों को ₹50 लाख मुफ्त देने का ऐलान नहीं किया।",
    "Breaking खबर: मोदी सरकार ne free 50 lakh scheme launch की है!",
    "Aaj sarkar ne sabhi logo ko muft 50 lakh dene ka bada daava kiya hai",
]
for t in tests:
    print(detect_language(t), " | ", t)
        """),
        code("""
# Devanagari-safe preprocessing preserves matras AND Hindi negation 'नहीं'!
raw_hi = "ब्रेकिंग न्यूज़! सरकार ने सभी नागरिकों को ₹50 लाख मुफ्त देने का ऐलान नहीं किया।"
print("RAW  :", raw_hi)
print("CLEAN:", clean_hindi_text(raw_hi))
        """),
        code("""
# Hindi Full-Article vs Headline-Only Leaderboards
print("=== Hindi Full-Article Leaderboard ===")
display(pd.read_csv(REPORTS_P3 / "hindi_full_leaderboard.csv"))

print("\\n=== Hindi Headline-Only Leaderboard (Shortcut Audit) ===")
display(pd.read_csv(REPORTS_P3 / "hindi_headline_leaderboard.csv"))

print("\\n=== Separate ENGLISH vs HINDI Comparison ===")
display(pd.read_csv(REPORTS_P3 / "english_vs_hindi_comparison.csv"))
        """),
        code("""
# Visualize CM, ROC Curves, and Separate EN vs HI Performance
display(Image(filename=str(REPORTS_P3 / "hindi_and_multilingual_evaluation.png")))
        """),
        code("""
# Shortcut audit: inspect strongest Hindi words driving Fake vs Real
meta = json.loads((ROOT / "backend" / "models" / "saved_model" / "hindi_metadata.json").read_text(encoding="utf-8"))
print("Domain caveat:", meta["domain_caveat"])
print("\\nTop Fake-leaning words (FULL ARTICLE):")
for w in meta["shortcut_audit_full"]["top_fake_leaning_words"]:
    print(f"  {w['word']:<20} {w['weight']:+.4f}")
print("\\nTop Real-leaning words (FULL ARTICLE):")
for w in meta["shortcut_audit_full"]["top_real_leaning_words"]:
    print(f"  {w['word']:<20} {w['weight']:+.4f}")
        """),
        code("""
# Live multilingual routing demo
for text in [
    "सरकार ने कल से हर नागरिक को 50 लाख रुपये मुफ्त देने का बड़ा दावा किया है।",
    "BREAKING: Celebrity couple announces surprise divorce after secret scandal!",
    "Aaj sarkar ne sabhi logo ko muft paisa dene ka daava kiya hai.",
]:
    out = predict_multilingual(text)
    print(f"\\nInput  : {text}")
    print(f"Lang   : {out['detected_language']['language_name']} -> routed={out['routed_language']}")
    print(f"Verdict: {out['prediction']} ({out['confidence']*100:.1f}%)")
    if out.get("domain_caveat"):
        print(f"Caveat : {out['domain_caveat'][:120]}...")
        """),
        md("""
### Next Step: Optional GPU Fine-Tuning (`XLM-RoBERTa`)
A complete, ready-to-run PyTorch + Hugging Face trainer is included at `backend/ml/multilingual_transformer.py`:

```bash
# On Google Colab (T4 GPU) or machine with PyTorch + GPU/MPS:
pip install torch transformers accelerate
python backend/ml/multilingual_transformer.py \
    --model xlm-roberta-base \
    --dataset hindi \
    --epochs 3 \
    --batch-size 16 \
    --output-dir backend/models/saved_model/xlmr_hindi
```

**Next Phase**: Phase 4 — Real-Time Fact-Checking Engine (Google Fact Check Tools API + Claim Extraction) & Image Verification (EXIF + Perceptual Hashing `pHash` + Similarity).
        """),
    ]
    out = NB_DIR / "06_multilingual_model.ipynb"
    nbf.write(nb, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
