# TruthLens AI

**AI-Powered Fake News Detection and Verification System**

- **Live Web App:** https://truthlens-ai-w9qx.onrender.com
- **Live API Docs (Swagger):** https://truthlens-ai-w9qx.onrender.com/docs
- **GitHub Repository:** https://github.com/hackerbhai9554-ai/Fake-News-Detection

> **Core Epistemic Principle**: TruthLens AI strictly separates **statistical Machine Learning predictions** (patterns learned from historical datasets) from **verified factual evidence** (retrieved from independent fact-checking publishers). A model prediction alone never proves that news is true or false.

---

## Project Status — All 8 Phases Complete

| Phase | Module | Status |
|---|---|---|
| Phase 1 | ML Models & Datasets (LIAR2 + FakeNewsNet, 8 supervised + 5 unsupervised) | Complete |
| Phase 2 | Explainable AI (LIME & SHAP), Threshold Tuning & Error Slices | Complete |
| Phase 3 | Hindi-English Support (Devanagari/Hinglish Detection, Shortcut Audit, XLM-RoBERTa Trainer) | Complete |
| Phase 4 | Fact-Checking Engine (Google Fact Check Tools API) & Image Verification (EXIF + pHash + OpenCV) | Complete |
| Phase 5 | FastAPI Backend, SQLAlchemy ORM Database & Security (Argon2 + JWT + SSRF + Rate Limit) | Complete |
| Phase 6 | Responsive Web App (Landing, Auth, Dashboard, Analyzer, Image Check, History, Chart.js Analytics) | Complete |
| Phase 7 | Google Chrome Extension (Manifest V3, minimal privacy-first permissions) | Complete |
| Phase 8 | Full Regression Suite, Static Security Audit, Dockerfile & Deployment Guide | Complete |

---

## System Architecture

```text
[Web UI (8 Responsive Pages + Chart.js)]   [Chrome Extension (Manifest V3)]
                     \                                  /
                      v  REST / JSON (JWT + CORS)      v
                       [FastAPI Backend (backend/main.py)]
   ├── Security Middleware   (headers, sliding-window rate limit, SSRF guard)
   ├── Auth Router           (Argon2id hashing, JWT + jti revocation logout)
   ├── Language Router       (English / Hindi Devanagari / Hinglish)
   ├── ML Prediction Engine  (calibrated sklearn pipelines + uncertainty band)
   ├── Explainable AI Engine (live LIME perturbations + exact SHAP LinearExplainer)
   ├── Fact-Check Engine     (bilingual claim extractor + Google Fact Check Tools API)
   ├── Image Verification    (Pillow validation, EXIF/GPS, pHash/dHash/aHash, OpenCV ELA)
   └── SQLAlchemy 2.0 ORM    (SQLite dev / PostgreSQL prod)
```

---

## Real Measured Test Results (Zero Fabricated Metrics)

### 1. English — LIAR2 Political Claims (`train=18,344 | valid=2,291 | test=2,288`)
- **Leakage prevention**: excluded post-verdict `justification` and speaker historical scorecard counts (`true_counts..pants_on_fire_counts`); removed **14 cross-split duplicate statements**.
- **Best saved calibrated model**: `Logistic Regression` (Platt scaling) → Acc `0.6788`, F1-Macro `0.6648`, ROC-AUC `0.7583`.
- **Uncertainty band** `[0.40, 0.60]`: abstains on `30.9%` → confident accuracy rises **`0.6788` → `0.7516`**.
- **Monotonic 6-class ranking**: mean predicted P(False) decreases strictly across `pants-fire` (`0.725`) → `false` (`0.675`) → `barely-true` (`0.546`) → `half-true` (`0.481`) → `mostly-true` (`0.464`) → `true` (`0.441`).
- **Strict subset** (excluding ambiguous `barely-true` & `half-true`): Acc **`0.7452`**, ROC-AUC **`0.8205`**.

### 2. English — FakeNewsNet Unseen-Publisher Headlines (`train=16,777 | valid=3,210 | test=1,713`)
- **Unseen-publisher split**: `GroupShuffleSplit` grouped by domain across 2,420 websites (**0 domain overlap** between train and test).
- **Best saved calibrated model**: `Linear SVM (Calibrated)` (selected on validation Macro-F1 `0.7655`):
  - Default `thr=0.50`: Acc `0.8103`, Precision `0.7832`, Recall `0.4600`, F1-Macro `0.7285`, ROC-AUC `0.8532`
  - **Tuned on validation `thr=0.38`**: Acc **`0.8103`**, Precision `0.6995`, Recall **`0.5832` (+12.3 pp)**, F1-Macro **`0.7539`**
- **Uncertainty band** `[0.28, 0.48]`: abstains on `14.0%` → confident accuracy rises **`0.8103` → `0.8547`**.

### 3. Hindi — QCRI/LlamaLens-Hindi (`fake-news`, CC-BY-NC-SA-4.0)
- **Caught cross-split leakage** in the official Hugging Face release: removed **435** duplicates from `dev` (31%) and **903** from `test` (33%) → clean splits `8,320 / 966 / 1,814`.
- **Full articles** (`Linear SVM Calibrated`): Acc `0.9961`, F1-Macro `0.9960`, ROC-AUC `0.9999`.
- **Headlines only** (`Logistic Regression`): Acc `0.9515`, F1-Macro `0.9495`, ROC-AUC `0.9884`.
- **Honest Shortcut Audit**: Top Fake-leaning terms included fact-check/debunk cues (`बूम` [BOOM Live], `वायरल`, `फर्जी`, `दावा`) because `Fake` rows are largely debunk articles paired with regular `Real` news. Metrics are therefore **never blended** with English.

*(Full leaderboards, confusion matrices, ROC curves, calibration curves, LIME/SHAP plots, and unsupervised clustering summaries live in `reports/phase1/`, `reports/phase2/`, and `reports/phase3/`.)*

---

## REST API Reference

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/api/auth/signup` | Public | Register account (Argon2id hash) |
| `POST` | `/api/auth/login` | Public | Sign in and receive JWT |
| `POST` | `/api/auth/logout` | Optional | Revoke JWT (`jti`) server-side |
| `GET` | `/api/auth/me` | Required | Current authenticated profile |
| `POST` | `/api/analyze` | Optional | Multilingual ML + LIME/SHAP + Fact-Check (saves if signed in) |
| `POST` | `/api/analyze-url` | Optional | SSRF-safe article fetch + full analysis |
| `POST` | `/api/fact-check` | Public | Bilingual claim extraction + Google Fact Check Tools API |
| `POST` | `/api/image-check` | Optional | Upload validation, EXIF/GPS, pHash/dHash/aHash, DB reuse & OpenCV ELA |
| `POST` | `/api/extension/analyze` | Optional | Chrome MV3 extension analysis endpoint |
| `GET` | `/api/history` | Required | User's own analysis history |
| `GET` | `/api/history/{id}` | Required | Single report detail (IDOR-protected) |
| `GET` | `/api/dashboard` | Required | User KPIs, language & trend analytics |
| `GET` | `/api/model-performance` | Public | Real measured metrics from `model_performance` table |
| `GET` | `/api/health` | Public | Health check |

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

---

## Quick Start

### A. Run Locally
```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. Configure environment variables (optional Google Fact Check API key & JWT secret)
cp .env.example .env

# 3. Run the web app + API server
uvicorn backend.main:app --reload
```
Open **`http://127.0.0.1:8000/`** for the web application, or **`http://127.0.0.1:8000/docs`** for Swagger UI.

### B. Run All Tests & Security Audit
```bash
source .venv/bin/activate
python tests/run_all_tests.py
```

### C. Load the Chrome Extension (Manifest V3)
1. Start the backend server (`uvicorn backend.main:app --reload`).
2. Visit `chrome://extensions/` → enable **Developer mode**.
3. Click **Load unpacked** → select `chrome-extension/`.

### D. Deploy with Docker Compose (FastAPI + PostgreSQL)
```bash
cp .env.example .env
# Edit .env: set strong JWT_SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build -d
```

### E. Optional: Fine-Tune XLM-RoBERTa on GPU (Google Colab T4 / MPS)
```bash
pip install torch transformers accelerate
python backend/ml/multilingual_transformer.py \
    --model xlm-roberta-base \
    --dataset hindi \
    --epochs 3 \
    --batch-size 16 \
    --output-dir backend/models/saved_model/xlmr_hindi
```

---

## Security Controls Implemented
- **Argon2id** password hashing + **JWT** revocation list (`revoked_tokens`) on logout
- Strict **IDOR defense** (`user_id` scoping on `/api/history` and `/api/history/{id}`)
- **SSRF protection** (`http/https` only, blocks private/loopback/link-local/`169.254.169.254`/IPv6-local IPs, hop-by-hop redirect validation, 2 MB cap)
- **File upload hardening** (Pillow magic-byte decoding, JPEG/PNG/WEBP/GIF allowlist, 10 MB cap, 40M px decompression bomb guard)
- **XSS-safe rendering** (`escapeHtml()` + `safeHttpUrl()` across web app & Chrome extension)
- **SQLAlchemy ORM** parameterized queries only (zero raw SQL string interpolation)
- Security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`) + per-IP sliding-window rate limiting (`429`)
- **Minimal MV3 extension permissions** (`activeTab`, `scripting` — no `<all_urls>`)

---

## Executed Jupyter Notebooks
1. [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb)
2. [02_data_preprocessing.ipynb](notebooks/02_data_preprocessing.ipynb)
3. [03_model_training.ipynb](notebooks/03_model_training.ipynb)
4. [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb)
5. [05_explainable_ai.ipynb](notebooks/05_explainable_ai.ipynb)
6. [06_multilingual_model.ipynb](notebooks/06_multilingual_model.ipynb)

---

## Honest Limitations & Future Scope
1. **Domain shift**: `FakeNewsNet` is 96% US entertainment news (`GossipCop`), while `LIAR2` is US political claims — both differ from Indian breaking news. Pairing ML with live fact-checking is critical.
2. **Hindi dataset shortcut**: `QCRI/LlamaLens-Hindi` (`fake-news`) contrasts debunk articles with regular news; collecting true claim-level Hindi datasets and fine-tuning `XLM-RoBERTa` on a GPU is a strong next upgrade.
3. **External Fact-Check coverage**: Requires a valid `GOOGLE_FACT_CHECK_API_KEY` in `.env` and only covers claims reviewed by participating fact-checkers.
4. **Password reset & persistent rate limiting**: Production deployments should add verified SMTP email reset tokens and Redis-backed rate limiting.
5. **Future enhancements**: Cross-source story clustering, user feedback loop for model drift monitoring, Hinglish transformer fine-tuning, and shareable PDF verification reports.

---

## Datasets & Licenses
- **LIAR2** (`chengxuphd/liar2`, Hugging Face) — **Apache-2.0 License**
- **FakeNewsNet** (`KaiDMML/FakeNewsNet`, GitHub) — **Academic research use**
- **QCRI/LlamaLens-Hindi** (`fake-news` subset, Hugging Face) — **CC-BY-NC-SA-4.0 License**
