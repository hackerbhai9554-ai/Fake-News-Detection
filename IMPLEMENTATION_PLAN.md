# TruthLens AI — Phase-by-Phase Implementation Plan

## System Architecture Overview

```
[Web UI / Chrome Extension (MV3)]
              │  HTTPS / REST (JSON + JWT)
              ▼
      [FastAPI Backend]
   ├── Auth & Security (Argon2 + JWT + SSRF + Rate Limit)
   ├── Language Detector (English / Hindi / Mixed)
   ├── ML Prediction Engine (Phase 1 classical + Phase 3 XLM-RoBERTa)
   ├── Explainable AI Engine (Phase 2 LIME + SHAP)
   ├── Fact-Check Engine (Phase 4 Claim Extractor + Google Fact Check API)
   ├── Image Verification (Phase 4 EXIF + pHash + Similarity + Lookup)
   └── SQLAlchemy ORM Database (SQLite dev / PostgreSQL prod)
```

> **Core Epistemic Rule**: TruthLens AI strictly separates **ML model predictions** (statistical patterns in text) from **verified factual evidence** (external fact-checks from named publishers). A model score alone never proves a claim is true or false.

---

## Phase Roadmap

| Phase | Name | Key Deliverables | Status |
|---|---|---|---|
| **1** | **ML Model & Dataset** | Real public datasets (LIAR2 + FakeNewsNet), EDA, leak-free preprocessing, 8 supervised classifiers (calibrated), 5 unsupervised methods (K-Means, DBSCAN, Agglomerative, PCA, LDA), real test metrics, saved versioned model, `predict.py`, notebooks 01–04 | **Complete** |
| **2** | **Explainable AI & Evaluation** | LIME & SHAP local/global explanations, notebook `05_explainable_ai.ipynb`, error analysis (false positives/negatives), threshold & calibration analysis | **Complete** |
| **3** | **Hindi-English Support** | Language detection, Hindi preprocessing (Devanagari-aware + Indic NLP), TALLIP / LlamaLens Hindi / FEVER-Sym-Indic-1500 datasets, XLM-RoBERTa & DistilBERT comparison, notebook `06_multilingual_model.ipynb`, separate EN vs HI evaluation | **Complete** |
| **4** | **Fact-Checking & Image Verification** | Claim extraction, Google Fact Check Tools API integration, semantic evidence ranker, EXIF metadata extraction, pHash perceptual hashing, duplicate/similarity search, SSRF-safe URL fetcher | **Complete** |
| **5** | **FastAPI & Database** | SQLAlchemy schema (`Users`, `NewsAnalysis`, `Evidence`, `ImageAnalysis`, `ModelPerformance`), Argon2 password hashing, JWT auth, rate limiting, all `/api/*` REST endpoints | **Complete** |
| **6** | **Frontend Web App** | Responsive Landing Page, Signup, Login, User Dashboard, News Analyzer (with XAI highlighting), Image Verification, History, Analytics Dashboard (Chart.js) | **Complete** |
| **7** | **Chrome Extension (MV3)** | `manifest.json`, popup UI, content script (explicit user-triggered text/headline/image extraction), background service worker | **Complete** |
| **8** | **Testing & Deployment** | Unit/integration tests (auth, RBAC, SSRF, ML predictions, uploads), security review, Docker / deployment guide, complete README & screenshots | **Complete** |

---

## Phase 1 Technical Design

### 1. Datasets Used (No Fabricated Data)
1. **LIAR2** (`chengxuphd/liar2`, Hugging Face, **Apache-2.0 License**)
   - ~23,000 professional fact-checker-labeled statements from PolitiFact with official `train` / `valid` / `test` splits.
   - Original 6 truthfulness labels preserved (`0: pants-fire`, `1: false`, `2: barely-true`, `3: half-true`, `4: mostly-true`, `5: true`).
   - Also provides `speaker`, `subject`, `context`, `date`, `statement`, `justification`.
   - **Important leakage rule**: We **do NOT** use the `justification` column as a model input feature! Why? Because `justification` is written by the fact-checker *after* determining the verdict — including it would be severe **target leakage** and produce artificially inflated accuracy that fails completely in the real world.
   - **Binary label mapping (explicitly documented & debatable!)**:
     - `0 (pants-fire), 1 (false), 2 (barely-true)` → `1` (Likely False / Misleading)
     - `3 (half-true), 4 (mostly-true), 5 (true)` → `0` (Mostly True / Supported)
     - *Note*: `half-true` and `barely-true` are borderline labels; we evaluate **both** (a) full 6→2 mapping and (b) strict high-confidence subset (`pants-fire/false` vs `mostly-true/true`) and keep the original 6-class label so we can study uncertainty transparently!
   - We also perform a **temporal check** using `date` and ensure zero duplicate normalized statements cross between train, validation, and test splits.

2. **FakeNewsNet** (`KaiDMML/FakeNewsNet`, GitHub, academic research dataset — PolitiFact & GossipCop)
   - News article **headlines** (`title`), `url`, and binary fake/real labels from PolitiFact and GossipCop.
   - Crucial advantage: Every record has a **source domain** extracted from `url`.
   - **Unseen-Publisher Evaluation**: We split FakeNewsNet by **domain (`GroupShuffleSplit` on publisher domain)** so that no website appearing in training appears in the test set. That tests real-world generalization instead of memorizing domain quirks!

### 2. Why We Do NOT Blindly Merge LIAR2 + FakeNewsNet
- LIAR2 rows are short spoken/written *political claims* labeled on a 6-point truthfulness scale.
- FakeNewsNet rows are *news article headlines* from PolitiFact and entertainment/celebrity news (GossipCop) labeled binary fake/real.
- Merging them blindly could teach the model topic bias (e.g., "celebrity headline = gossipcop, political quote = liar2"). Instead, we train and evaluate cleanly on **each dataset separately**, documenting exact performance on both!

### 3. Algorithms Trained in Phase 1
- **Supervised (8 models)**: Logistic Regression, Multinomial Naive Bayes, Linear SVM (calibrated), Decision Tree, Random Forest, KNN, Gradient Boosting, XGBoost.
- **Probability Calibration**: `CalibratedClassifierCV` (sigmoid/Platt scaling) so confidence percentages reflect true empirical probabilities instead of overconfident raw scores.
- **Unsupervised (5 methods, exploratory only)**: K-Means Clustering, DBSCAN, Agglomerative Clustering, PCA (2D projection), Latent Dirichlet Allocation (LDA topic modeling).

### 4. Uncertainty Threshold Rule
When predicting on new text, if the calibrated probability falls inside the uncertain zone (e.g., `0.40 <= P(class) <= 0.60`), `predict.py` returns **`"Uncertain — Needs Verification"`** instead of forcing a binary Fake/Real label.
