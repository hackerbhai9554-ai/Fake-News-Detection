"""Shared project paths and configuration constants for TruthLens AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
MODELS_DIR = BACKEND_DIR / "models" / "saved_model"

DATASETS_DIR = PROJECT_ROOT / "datasets"
EN_RAW_DIR = DATASETS_DIR / "english" / "raw"
EN_PROCESSED_DIR = DATASETS_DIR / "english" / "processed"
HI_RAW_DIR = DATASETS_DIR / "hindi" / "raw"
HI_PROCESSED_DIR = DATASETS_DIR / "hindi" / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports" / "phase1"

# Ensure key runtime directories exist
for _dir in (MODELS_DIR, EN_PROCESSED_DIR, HI_PROCESSED_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
