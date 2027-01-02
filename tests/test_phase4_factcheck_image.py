"""
Phase 4 Verification Tests for TruthLens AI
===========================================
Tests:
  1. SSRF URL validator blocks private/loopback/metadata/non-http/credential URLs.
  2. Bilingual (EN + HI) claim extractor ranks quantitative verifiable claims higher.
  3. Fact-check API handles missing API key cleanly (zero fabricated evidence).
  4. Evidence ranker accurately ranks & categorizes Supported / Contradicted / Mixed / Insufficient.
  5. Image verification rejects invalid files, extracts metadata neutrally, detects
     resized/recompressed near-duplicates via pHash, and computes OpenCV ELA/sharpness.
"""

import io
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw

from backend.fact_check.claim_extractor import extract_claims
from backend.fact_check.evidence_ranker import rank_evidence, summarize_evidence_category
from backend.fact_check.search import search_fact_checks
from backend.image_verification.hashing import compute_perceptual_hashes, hamming_distance
from backend.image_verification.metadata import extract_image_metadata
from backend.image_verification.similarity import verify_image
from backend.security_utils import SSRFBlockedError, sanitize_external_text, validate_public_url


def test_ssrf_protection():
    blocked_urls = [
        "http://127.0.0.1:8000/api/history",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/admin",
        "http://10.0.0.1/secret",
        "http://localhost/health",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com/",
        "http://[::1]/",
    ]
    for u in blocked_urls:
        try:
            validate_public_url(u, resolve_dns=False)
            raise AssertionError(f"SSRF check FAILED to block: {u}")
        except SSRFBlockedError:
            pass

    # Valid public IP literal must pass
    assert validate_public_url("https://8.8.8.8/test", resolve_dns=False) == "https://8.8.8.8/test"
    assert sanitize_external_text("<b>Safe</b> <script>alert(1)</script> text") == "Safe alert(1) text"
    print(f"[PASS] SSRF protection blocked all {len(blocked_urls)} malicious/internal URLs")


def test_claim_extractor_en_hi():
    en_text = "Good morning everyone! Hope you are well. In 2026 the government announced a 50% tax cut for small businesses."
    en_claims = extract_claims(en_text, max_claims=2)
    assert len(en_claims) >= 1 and "50%" in en_claims[0]["claim"]

    hi_text = "नमस्कार दोस्तों। सरकार ने 2026 में हर नागरिक को 50 लाख रुपये मुफ्त देने की घोषणा की।"
    hi_claims = extract_claims(hi_text, max_claims=2)
    assert len(hi_claims) >= 1 and "50 लाख" in hi_claims[0]["claim"]
    print(f"[PASS] Claim extractor EN top='{en_claims[0]['claim'][:65]}...' | HI top='{hi_claims[0]['claim'][:45]}...'")


def test_fact_check_no_key_and_ranking():
    old_key = os.environ.pop("GOOGLE_FACT_CHECK_API_KEY", None)
    try:
        res = search_fact_checks("Government announces free 50 lakh rupees for citizens")
        assert res["status"] == "api_key_not_configured"
        assert res["results"] == []
    finally:
        if old_key is not None:
            os.environ["GOOGLE_FACT_CHECK_API_KEY"] = old_key

    # Synthetic unit-test fixtures strictly to verify ranking & categorization logic
    sample_records = [
        {
            "matched_claim": "Government announces free 50 lakh rupees for every citizen",
            "review_title": "Viral post claiming free 50 lakh scheme is false",
            "source_name": "Example Test Fixture A",
            "source_url": "https://example.com/a",
            "source_verdict": "False",
        },
        {
            "matched_claim": "Unrelated sports championship match result yesterday",
            "review_title": "Team wins football final",
            "source_name": "Example Test Fixture B",
            "source_url": "https://example.com/b",
            "source_verdict": "True",
        },
    ]
    ranked = rank_evidence("Government announces free 50 lakh rupees for every citizen", sample_records)
    assert ranked[0]["source_name"] == "Example Test Fixture A"
    assert summarize_evidence_category(ranked) == "Contradicted by available evidence"

    mixed_records = [
        {**sample_records[0], "source_verdict": "True"},
        {**sample_records[0], "source_name": "Example Test Fixture C", "source_verdict": "False"},
    ]
    assert summarize_evidence_category(rank_evidence(sample_records[0]["matched_claim"], mixed_records)) == "Mixed or conflicting evidence"
    assert summarize_evidence_category([]) == "Insufficient evidence"
    print("[PASS] Fact-check missing-key guard & evidence ranker/categorizer passed")


def _make_test_image_bytes(variant: str = "original") -> bytes:
    img = Image.new("RGB", (320, 240), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    if variant in ("original", "resized"):
        draw.rectangle([20, 30, 180, 190], fill=(30, 90, 200))
        draw.ellipse([150, 70, 290, 210], fill=(220, 60, 40))
        draw.line([(0, 0), (320, 240)], fill=(20, 180, 80), width=6)
        if variant == "resized":
            img = img.resize((160, 120))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=65)
            return buf.getvalue()
    else:
        # Completely unrelated pattern
        draw.rectangle([0, 0, 320, 120], fill=(10, 10, 10))
        draw.polygon([(20, 220), (160, 120), (300, 220)], fill=(250, 200, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_image_verification_pipeline():
    # Invalid bytes rejected
    try:
        extract_image_metadata(b"not an image at all", filename="evil.jpg")
        raise AssertionError("Should reject non-image bytes!")
    except ValueError:
        pass

    orig_bytes = _make_test_image_bytes("original")
    resized_bytes = _make_test_image_bytes("resized")
    other_bytes = _make_test_image_bytes("other")

    h_orig = compute_perceptual_hashes(orig_bytes)
    h_res = compute_perceptual_hashes(resized_bytes)
    h_oth = compute_perceptual_hashes(other_bytes)

    dist_same = hamming_distance(h_orig["phash"], h_res["phash"])
    dist_diff = hamming_distance(h_orig["phash"], h_oth["phash"])
    assert dist_same <= 8, f"Expected near-duplicate pHash distance <= 8, got {dist_same}"
    assert dist_diff > dist_same, "Unrelated image should be farther than resized copy"

    with tempfile.TemporaryDirectory() as tmpdir:
        reg = Path(tmpdir) / "reg.json"
        r1 = verify_image(orig_bytes, filename="orig.png", register_hash=True, registry_path=reg)
        assert r1["metadata"]["has_exif"] is False
        assert "NOT proof of fake" in r1["metadata"]["indicators"][0]
        assert r1["similarity"]["possible_reuse_detected"] is False

        r2 = verify_image(resized_bytes, filename="resized.jpg", register_hash=False, registry_path=reg)
        assert r2["similarity"]["possible_reuse_detected"] is True
        assert r2["similarity"]["matches"][0]["similarity_score"] >= 0.85
        assert r2["forensic_signals"]["laplacian_sharpness"] >= 0

    print(f"[PASS] Image verification: pHash(orig vs resized)={dist_same}, pHash(orig vs other)={dist_diff}, reuse detected=True")


if __name__ == "__main__":
    test_ssrf_protection()
    test_claim_extractor_en_hi()
    test_fact_check_no_key_and_ranking()
    test_image_verification_pipeline()
    print("\nALL PHASE 4 TESTS PASSED!")
