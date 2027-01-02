"""
Phase 5 End-to-End FastAPI, Database & Security Tests
=====================================================
Uses an isolated temporary SQLite database so local dev data stays clean.
"""

import io
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Point DATABASE_URL at a temp SQLite file BEFORE importing backend.main
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DIR.name}/test_truthlens.db"
os.environ["RATE_LIMIT_PER_MINUTE"] = "200"
os.environ.pop("GOOGLE_FACT_CHECK_API_KEY", None)

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app


def _make_png_and_resized_jpeg():
    img = Image.new("RGB", (300, 220), (235, 235, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 170, 170], fill=(20, 80, 190))
    d.ellipse([130, 60, 270, 200], fill=(210, 50, 40))
    b1 = io.BytesIO()
    img.save(b1, format="PNG")
    b2 = io.BytesIO()
    img.resize((150, 110)).save(b2, format="JPEG", quality=70)
    return b1.getvalue(), b2.getvalue()


def run_all_tests():
    with TestClient(app) as client:
        # 1. Health & Security Headers
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        print("[PASS] /api/health & security headers verified")

        # 2. Seeded REAL model performance metrics
        r = client.get("/api/model-performance")
        assert r.status_code == 200
        ds = r.json()["datasets"]
        assert "liar2" in ds and "fakenewsnet" in ds and "hindi_full" in ds
        assert len(ds["liar2"]) >= 8
        print(f"[PASS] /api/model-performance seeded real metrics: {list(ds.keys())}")

        # 3. Signup, duplicate rejection, wrong password, login, /me
        s1 = client.post("/api/auth/signup", json={
            "full_name": "Alice Test",
            "email": "alice@truthlens.edu",
            "password": "StrongPassword!123",
            "confirm_password": "StrongPassword!123",
        })
        assert s1.status_code == 201, s1.text
        tok_a = s1.json()["access_token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}

        dup = client.post("/api/auth/signup", json={
            "full_name": "Alice Dup",
            "email": "alice@truthlens.edu",
            "password": "StrongPassword!123",
        })
        assert dup.status_code == 409

        bad_login = client.post("/api/auth/login", json={"email": "alice@truthlens.edu", "password": "wrong"})
        assert bad_login.status_code == 401

        me = client.get("/api/auth/me", headers=hdr_a)
        assert me.status_code == 200 and me.json()["email"] == "alice@truthlens.edu"
        print("[PASS] Auth signup, Argon2 login, duplicate & wrong-password checks passed")

        # 4. Signup User B for IDOR isolation check
        s2 = client.post("/api/auth/signup", json={
            "full_name": "Bob Test",
            "email": "bob@truthlens.edu",
            "password": "AnotherPassword!456",
        })
        assert s2.status_code == 201
        hdr_b = {"Authorization": f"Bearer {s2.json()['access_token']}"}

        # 5. Analyze English (with LIME/SHAP) & Hindi as User A
        an_en = client.post("/api/analyze", headers=hdr_a, json={
            "headline": "SHOCKING: Government announces free 50 lakh for every citizen!",
            "text": "A viral message claims every citizen will receive 50 lakh rupees tomorrow morning.",
            "language": "auto",
            "domain": "liar2",
            "include_explanation": True,
            "include_fact_check": True,
        })
        assert an_en.status_code == 200, an_en.text
        en_data = an_en.json()
        assert en_data["saved_to_history"] is True
        aid_a = en_data["analysis_id"]
        assert en_data["explanation"]["lime"] is not None
        assert en_data["explanation"]["shap"] is not None
        assert en_data["fact_check"]["status"] == "api_key_not_configured"

        an_hi = client.post("/api/analyze", headers=hdr_a, json={
            "text": "सरकार ने कल से हर नागरिक को 50 लाख रुपये मुफ्त देने का बड़ा दावा किया है।",
            "language": "auto",
            "include_explanation": True,
            "include_fact_check": True,
        })
        assert an_hi.status_code == 200 and an_hi.json()["routed_language"] == "hi"
        print(f"[PASS] /api/analyze EN (id={aid_a}, LIME+SHAP OK) & HI (routed=hi) saved to DB")

        # 6. IDOR Protection: User B MUST NOT see User A's history!
        unauth_h = client.get("/api/history")
        assert unauth_h.status_code == 401
        hb = client.get("/api/history", headers=hdr_b)
        assert hb.status_code == 200 and hb.json()["count"] == 0
        idor = client.get(f"/api/history/{aid_a}", headers=hdr_b)
        assert idor.status_code == 404
        ha = client.get(f"/api/history/{aid_a}", headers=hdr_a)
        assert ha.status_code == 200 and ha.json()["id"] == aid_a
        print("[PASS] Strict user isolation & IDOR protection verified")

        # 7. Dashboard analytics
        dash = client.get("/api/dashboard", headers=hdr_a)
        assert dash.status_code == 200
        assert dash.json()["totals"]["total_analyzed"] == 2
        assert dash.json()["language_distribution"].get("hi") == 1
        print(f"[PASS] /api/dashboard real DB stats: {dash.json()['totals']}")

        # 8. SSRF protection on /api/analyze-url
        for evil in ("http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8000/api/health"):
            rr = client.post("/api/analyze-url", json={"url": evil})
            assert rr.status_code == 400, f"Expected 400 SSRF block for {evil}, got {rr.status_code}"
        print("[PASS] /api/analyze-url SSRF protection verified")

        # 9. Standalone /api/fact-check & /api/extension/analyze
        fc = client.post("/api/fact-check", json={"text": "Government announced 50% tax cut in 2026."})
        assert fc.status_code == 200 and fc.json()["evidence_category"] == "Insufficient evidence"
        ext = client.post("/api/extension/analyze", json={
            "title": "BREAKING: Celebrity couple splits!",
            "text": "A shocking rumor claims a secret divorce was announced yesterday.",
            "page_url": "https://example-news.com/story",
        })
        assert ext.status_code == 200 and "prediction" in ext.json()
        print("[PASS] /api/fact-check & /api/extension/analyze verified")

        # 10. Image upload validation + DB-backed pHash duplicate detection
        bad_img = client.post("/api/image-check", files={"file": ("fake.png", b"not-an-image", "image/png")})
        assert bad_img.status_code == 400

        png_bytes, jpg_bytes = _make_png_and_resized_jpeg()
        up1 = client.post("/api/image-check", headers=hdr_a, files={"file": ("orig.png", png_bytes, "image/png")})
        assert up1.status_code == 200 and up1.json()["similarity"]["possible_reuse_detected"] is False
        up2 = client.post("/api/image-check", headers=hdr_a, files={"file": ("reup.jpg", jpg_bytes, "image/jpeg")})
        assert up2.status_code == 200 and up2.json()["similarity"]["possible_reuse_detected"] is True
        print("[PASS] /api/image-check invalid rejection & DB-backed pHash reuse detection verified")

        # 11. Logout genuinely revokes JWT
        lo = client.post("/api/auth/logout", headers=hdr_a)
        assert lo.status_code == 200
        after_lo = client.get("/api/auth/me", headers=hdr_a)
        assert after_lo.status_code == 401
        print("[PASS] /api/auth/logout genuinely revoked JWT token")

    print("\nALL PHASE 5 API & SECURITY TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
