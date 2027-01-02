"""
Generates Phase 1 Jupyter notebooks using nbformat so they are clean, well-structured,
and ready to execute against the real LIAR2 and FakeNewsNet datasets.

Notebooks generated:
  - notebooks/01_data_exploration.ipynb
  - notebooks/02_data_preprocessing.ipynb
  - notebooks/03_model_training.ipynb
  - notebooks/04_model_evaluation.ipynb
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def save_nb(name: str, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = cells
    out = NB_DIR / name
    nbf.write(nb, out)
    print(f"Wrote {out}")


def build_01_eda():
    save_nb("01_data_exploration.ipynb", [
        md("""
# TruthLens AI — Notebook 01: Data Exploration (EDA)

In this notebook we inspect the **two real, public English research datasets** before doing any cleaning or training:

1. **LIAR2** (`chengxuphd/liar2`, Apache-2.0 License) — ~23,000 PolitiFact statements with 6 truthfulness classes.
2. **FakeNewsNet** (`KaiDMML/FakeNewsNet`) — PolitiFact and GossipCop news headlines with source URLs.

**Key learning goal**: Always inspect raw columns first to catch *missing values*, *duplicates*, *class imbalance*, and **data leakage columns** (`justification` and speaker historical scorecard counts in LIAR2!).
        """),
        code("""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
ROOT = Path("..").resolve()
RAW = ROOT / "datasets" / "english" / "raw"

liar_train = pd.read_csv(RAW / "liar2" / "train.csv")
print("LIAR2 train shape:", liar_train.shape)
print("Columns:", list(liar_train.columns))
liar_train[["id", "label", "date", "speaker", "statement"]].head(3)
        """),
        code("""
print("Missing values in LIAR2 train:")
print(liar_train.isna().sum())

label_names = {
    0: "0: pants-fire", 1: "1: false", 2: "2: barely-true",
    3: "3: half-true", 4: "4: mostly-true", 5: "5: true"
}
vc = liar_train["label"].map(label_names).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 4))
vc.plot(kind="bar", color="steelblue", ax=ax)
ax.set_title("LIAR2 Original 6-Class Label Distribution (Train Split)")
ax.set_ylabel("Number of Statements")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()
        """),
        code("""
# Inspect FakeNewsNet raw CSV files
fnn_files = [
    ("politifact_fake.csv", "politifact", "fake"),
    ("politifact_real.csv", "politifact", "real"),
    ("gossipcop_fake.csv", "gossipcop", "fake"),
    ("gossipcop_real.csv", "gossipcop", "real"),
]
rows = []
for fname, sub, lbl in fnn_files:
    df = pd.read_csv(RAW / "fakenewsnet" / fname)
    rows.append({"file": fname, "source": sub, "label": lbl, "rows": len(df), "missing_title": int(df["title"].isna().sum())})
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=summary, x="source", y="rows", hue="label", ax=ax)
ax.set_title("FakeNewsNet Raw Headline Counts (Notice GossipCop Imbalance!)")
plt.tight_layout()
plt.show()
        """),
        md("""
### Key Findings from Raw Data Inspection
- **LIAR2** contains `justification` (written *after* fact-checking) and `true_counts..pants_on_fire_counts` (speaker scorecard). We **exclude both** to avoid catastrophic target leakage and keep the model realistic for arbitrary news inputs.
- **FakeNewsNet** is imbalanced (especially GossipCop real vs. fake headlines). That's why we use `class_weight="balanced"` and evaluate using **Macro F1** and **ROC-AUC**, not accuracy alone!
- We keep LIAR2 and FakeNewsNet **separate** because political claims and celebrity/news headlines come from different distributions.
        """),
    ])


def build_02_preprocess():
    save_nb("02_data_preprocessing.ipynb", [
        md("""
# TruthLens AI — Notebook 02: Data Preprocessing & Leak-Free Splits

This notebook inspects the output of `backend/ml/preprocess.py`:
- Lowercasing, HTML/URL normalization, punctuation stripping while **preserving negation words** (`not`, `no`, `never`) and numbers.
- Exact & normalized deduplication **within and across splits** (train/valid/test).
- **Unseen-publisher split** (`GroupShuffleSplit` on publisher domain) for FakeNewsNet so the test set measures generalization to new websites.
        """),
        code("""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("..").resolve()
PROC = ROOT / "datasets" / "english" / "processed"

for ds in ("liar2", "fakenewsnet"):
    with open(PROC / ds / "summary.json") as f:
        print(f"=== {ds.upper()} SUMMARY ===")
        print(json.dumps(json.load(f), indent=2))
        """),
        code("""
# Compare raw vs cleaned text examples
liar_tr = pd.read_csv(PROC / "liar2" / "train.csv")
print("Sample LIAR2 raw vs clean text:")
for _, row in liar_tr[["text", "clean_text", "orig_label_name", "binary_label"]].head(4).iterrows():
    print(f"[{row['orig_label_name']} -> bin={row['binary_label']}]")
    print("  RAW  :", row["text"])
    print("  CLEAN:", row["clean_text"])
        """),
        code("""
# Sanity check: verify ZERO normalized headline / domain leakage in FakeNewsNet
fnn_tr = pd.read_csv(PROC / "fakenewsnet" / "train.csv")
fnn_te = pd.read_csv(PROC / "fakenewsnet" / "test.csv")
tr_doms = set(fnn_tr.loc[fnn_tr["domain"] != "unknown", "domain"])
te_doms = set(fnn_te.loc[fnn_te["domain"] != "unknown", "domain"])
print("FakeNewsNet known train domains:", len(tr_doms))
print("FakeNewsNet known test domains :", len(te_doms))
print("Domain overlap (must be 0)     :", len(tr_doms & te_doms))
        """),
    ])


def build_03_training():
    save_nb("03_model_training.ipynb", [
        md("""
# TruthLens AI — Notebook 03: Supervised & Unsupervised ML Training Summary

In Phase 1, `backend/ml/train.py` trains **8 supervised algorithms** on TF-IDF features (full sparse matrix for linear/NB/SVM/tree/RF/KNN, and `TruncatedSVD(128)` dense features for Gradient Boosting & XGBoost) with:
- Leak-free fitting (TF-IDF & SVD fit **only** on the training split).
- 3-fold stratified cross-validation on train for stability checks.
- Model selection strictly on **validation Macro-F1** (keeping `test` untouched).
- Probability calibration (`CalibratedClassifierCV`, sigmoid/Platt scaling).

And `backend/ml/unsupervised.py` runs **5 exploratory unsupervised techniques**: K-Means, DBSCAN, Agglomerative Clustering, PCA, and LDA Topic Modeling (plus near-duplicate discovery).
        """),
        code("""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("..").resolve()
REPORTS = ROOT / "reports" / "phase1"

print("=== LIAR2 Leaderboard (Real Held-Out Test Set) ===")
display(pd.read_csv(REPORTS / "liar2_leaderboard.csv"))

print("\\n=== FakeNewsNet Leaderboard (Unseen-Publisher Test Set) ===")
display(pd.read_csv(REPORTS / "fakenewsnet_leaderboard.csv"))
        """),
        code("""
# Inspect strict LIAR2 diagnostic (excluding borderline barely-true & half-true)
with open(REPORTS / "liar2_strict_diagnostic.json") as f:
    print("LIAR2 Strict Subset Diagnostic (pants-fire/false vs mostly-true/true):")
    print(json.dumps(json.load(f), indent=2))
        """),
        code("""
# Inspect LDA topics & K-Means clusters (exploratory only!)
for ds in ("liar2", "fakenewsnet"):
    with open(REPORTS / f"{ds}_unsupervised_summary.json") as f:
        u = json.load(f)
    print(f"\\n=== {ds.upper()} Unsupervised Exploration ===")
    print("K-Means best_k:", u["kmeans"]["best_k"], "silhouette:", u["kmeans"]["best_silhouette"])
    print("DBSCAN outliers:", u["dbscan"]["outlier_count"], f"({u['dbscan']['outlier_fraction']:.1%})")
    print("LDA topics:")
    for t, words in u["lda_topics"].items():
        print(f"  {t}: {', '.join(words)}")
        """),
    ])


def build_04_evaluation():
    save_nb("04_model_evaluation.ipynb", [
        md("""
# TruthLens AI — Notebook 04: Real Test Evaluation, Diagnostics & Error Analysis

This notebook displays the **actual held-out test metrics**, confusion matrices, ROC curves, probability calibration curves, unsupervised PCA/DBSCAN visuals, and sample false positives / false negatives.
        """),
        code("""
import json
from pathlib import Path
from IPython.display import Image, display

ROOT = Path("..").resolve()
REPORTS = ROOT / "reports" / "phase1"

for ds in ("liar2", "fakenewsnet"):
    print(f"\\n{'='*60}\\n{ds.upper()} CLASSIFICATION REPORT\\n{'='*60}")
    print((REPORTS / f"{ds}_classification_report.txt").read_text())
    display(Image(filename=str(REPORTS / f"{ds}_model_comparison.png")))
    display(Image(filename=str(REPORTS / f"{ds}_diagnostics.png")))
    display(Image(filename=str(REPORTS / f"{ds}_unsupervised_pca_clusters.png")))
        """),
        code("""
# Inspect high-confidence mistakes to understand model limitations
for ds in ("liar2", "fakenewsnet"):
    with open(REPORTS / f"{ds}_error_samples.json") as f:
        err = json.load(f)
    print(f"\\n=== {ds.upper()} Error Samples (FP={err['false_positives_count']}, FN={err['false_negatives_count']}) ===")
    print("Top False Positives (actually Real/True, predicted Fake/False):")
    for row in err["top_confident_false_positives"][:3]:
        print(f"  p_fake={row['prob_fake']:.3f} | {row['text'][:120]}")
    print("Top False Negatives (actually Fake/False, predicted Real/True):")
    for row in err["top_confident_false_negatives"][:3]:
        print(f"  p_fake={row['prob_fake']:.3f} | {row['text'][:120]}")
        """),
        md("""
### Next Step: Phase 2 — Explainable AI (LIME & SHAP)
In Phase 2 we will build `notebooks/05_explainable_ai.ipynb` and `backend/ml/explain.py` so users can see **which exact words** pushed the model toward its statistical prediction (never claiming those words prove truth or falsehood).
        """),
    ])


if __name__ == "__main__":
    build_01_eda()
    build_02_preprocess()
    build_03_training()
    build_04_evaluation()
