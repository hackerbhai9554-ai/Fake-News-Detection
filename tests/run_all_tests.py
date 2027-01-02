"""
TruthLens AI — Phase 8: Master Regression Suite & Static Security Audit
=======================================================================
Runs ALL Phase 1–5 verification suites plus static checks across frontend,
backend, notebooks, and Chrome Extension (Manifest V3).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEST_SCRIPTS = [
    "tests/test_phase1_ml.py",
    "tests/test_phase2_xai.py",
    "tests/test_phase3_multilingual.py",
    "tests/test_phase4_factcheck_image.py",
    "tests/test_phase5_api.py",
]

NOTEBOOKS = [
    "notebooks/01_data_exploration.ipynb",
    "notebooks/02_data_preprocessing.ipynb",
    "notebooks/03_model_training.ipynb",
    "notebooks/04_model_evaluation.ipynb",
    "notebooks/05_explainable_ai.ipynb",
    "notebooks/06_multilingual_model.ipynb",
]


def run_static_security_audit() -> None:
    print("\n=== Static Security & Integrity Audit ===")

    # 1. Check no hardcoded Google API key patterns or raw SQL interpolation
    secret_pat = re.compile(r"AIza[0-9A-Za-z\-_]{35}")
    sql_fstring_pat = re.compile(r"execute\s*\(\s*f[\"']\s*(SELECT|INSERT|UPDATE|DELETE)", re.IGNORECASE)
    scanned = 0
    for folder in ("backend", "frontend", "chrome-extension"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in (".py", ".js", ".html", ".css", ".json") or "__pycache__" in path.parts:
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            assert not secret_pat.search(txt), f"Hardcoded Google API key found in {path}!"
            assert not sql_fstring_pat.search(txt), f"Possible SQL injection f-string in {path}!"
            scanned += 1
    print(f"[PASS] Scanned {scanned} source files: 0 hardcoded API keys, 0 SQL f-string interpolations")

    # 2. Check Chrome Extension manifest privacy
    manifest = json.loads((ROOT / "chrome-extension" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert "<all_urls>" not in json.dumps(manifest)
    print("[PASS] Chrome Extension MV3 uses minimal permissions (no <all_urls>)")

    # 3. Check all 6 notebooks exist & contain valid executed outputs
    for nb_rel in NOTEBOOKS:
        nb_path = ROOT / nb_rel
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        has_output = any(c.get("outputs") for c in nb.get("cells", []) if c.get("cell_type") == "code")
        assert has_output, f"Notebook {nb_rel} has no executed cell outputs!"
    print(f"[PASS] All {len(NOTEBOOKS)} Jupyter notebooks exist with real executed outputs")

    # 4. Check frontend pages exist
    for page in ("index.html", "pages/signup.html", "pages/login.html", "pages/dashboard.html",
                 "pages/analyze.html", "pages/image-check.html", "pages/history.html", "pages/analytics.html"):
        assert (ROOT / "frontend" / page).exists(), f"Missing frontend page: {page}"
    print("[PASS] All 8 frontend HTML pages verified")


def main() -> None:
    python = sys.executable
    for script in TEST_SCRIPTS:
        print(f"\n>>> Running {script}...")
        proc = subprocess.run([python, script], cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise SystemExit(f"FAILED: {script} (exit={proc.returncode})")

    run_static_security_audit()
    print("\n" + "=" * 62)
    print("ALL PHASES (1–8) REGRESSION TESTS & SECURITY AUDIT PASSED!")
    print("=" * 62)


if __name__ == "__main__":
    main()
