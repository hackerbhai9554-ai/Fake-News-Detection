"""
TruthLens AI — Phase 4: Official Google Fact Check Tools API Client
==================================================================

Queries: https://factchecktools.googleapis.com/v1alpha1/claims:search
(and `claims:imageSearch` for public SSRF-validated image URLs).

STRICT ANTI-HALLUCINATION RULES:
  - API key is read ONLY from `GOOGLE_FACT_CHECK_API_KEY` env var (never hardcoded).
  - Never invents evidence, publisher names, ratings, or URLs.
  - Never treats a missing key, network error, or zero results as proof that news is Fake!
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import requests

from backend.security_utils import SSRFBlockedError, sanitize_external_text, validate_public_url

FACT_CHECK_SEARCH_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
FACT_CHECK_IMAGE_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:imageSearch"
API_TIMEOUT_SEC = 10


def _get_api_key() -> str:
    return (os.environ.get("GOOGLE_FACT_CHECK_API_KEY") or "").strip()


def _parse_claims_response(payload: dict) -> List[Dict[str, Any]]:
    """Normalize Google Fact Check API JSON into safe, plain-text evidence records."""
    parsed: List[Dict[str, Any]] = []
    for item in payload.get("claims", []) or []:
        claim_text = sanitize_external_text(item.get("text", ""), max_len=350)
        claimant = sanitize_external_text(item.get("claimant", ""), max_len=120)
        claim_date = sanitize_external_text(item.get("claimDate", ""), max_len=40)

        for rev in item.get("claimReview", []) or []:
            pub = rev.get("publisher", {}) or {}
            raw_url = str(rev.get("url", "")).strip()
            # Only keep valid http/https URLs (defends frontend against javascript: XSS links!)
            if raw_url and not raw_url.lower().startswith(("http://", "https://")):
                raw_url = ""
            parsed.append({
                "matched_claim": claim_text,
                "claimant": claimant,
                "claim_date": claim_date,
                "source_name": sanitize_external_text(pub.get("name") or pub.get("site") or "Unknown Publisher", 120),
                "source_site": sanitize_external_text(pub.get("site", ""), 100),
                "source_url": raw_url,
                "review_title": sanitize_external_text(rev.get("title", ""), 220),
                "source_verdict": sanitize_external_text(rev.get("textualRating", "No rating provided"), 120),
                "publication_date": sanitize_external_text(rev.get("reviewDate", ""), 40),
                "language_code": sanitize_external_text(rev.get("languageCode", ""), 16),
            })
    return parsed


def search_fact_checks(
    query: str,
    language_code: str | None = None,
    page_size: int = 8,
) -> Dict[str, Any]:
    """
    Search official Google Fact Check Tools API for published fact-checks.

    Always returns a structured dict with explicit `status`:
      - "ok"                    : matches retrieved
      - "no_matching_fact_check": API responded cleanly, zero matches found
      - "api_key_not_configured": env var missing (explains how to configure)
      - "error"                 : network/HTTP failure (NOT treated as fake!)
    """
    q = (query or "").strip()[:250]
    if len(q) < 5:
        return {"status": "error", "message": "Claim query too short.", "results": []}

    api_key = _get_api_key()
    if not api_key or api_key.startswith("your-"):
        return {
            "status": "api_key_not_configured",
            "message": (
                "GOOGLE_FACT_CHECK_API_KEY is not configured in environment variables. "
                "Live external fact-checks were skipped (this does NOT mean the claim is fake). "
                "Set GOOGLE_FACT_CHECK_API_KEY in `.env` after enabling the Fact Check Tools API "
                "in Google Cloud Console."
            ),
            "results": [],
        }

    params: Dict[str, Any] = {
        "query": q,
        "key": api_key,
        "pageSize": max(1, min(int(page_size), 15)),
    }
    if language_code in ("en", "hi"):
        params["languageCode"] = language_code

    try:
        resp = requests.get(FACT_CHECK_SEARCH_URL, params=params, timeout=API_TIMEOUT_SEC)
        resp.raise_for_status()
        results = _parse_claims_response(resp.json())
    except requests.RequestException as exc:
        return {
            "status": "error",
            "message": f"Fact Check API request failed ({type(exc).__name__}). Search failure is NOT proof of misinformation.",
            "results": [],
        }

    if not results:
        return {
            "status": "no_matching_fact_check",
            "message": "No matching published fact-check was found for this claim. Absence of a fact-check does NOT prove a claim is true or false.",
            "results": [],
        }

    return {"status": "ok", "message": f"Retrieved {len(results)} published fact-check record(s).", "results": results}


def search_fact_checks_by_image_url(image_url: str, page_size: int = 8) -> Dict[str, Any]:
    """Search Google Fact Check Tools `claims:imageSearch` for a publicly accessible image URL."""
    try:
        safe_url = validate_public_url(image_url, resolve_dns=True)
    except SSRFBlockedError as exc:
        return {"status": "error", "message": f"Image URL rejected: {exc}", "results": []}

    api_key = _get_api_key()
    if not api_key or api_key.startswith("your-"):
        return {
            "status": "api_key_not_configured",
            "message": "GOOGLE_FACT_CHECK_API_KEY is not configured; reverse fact-check image search was skipped.",
            "results": [],
        }

    try:
        resp = requests.get(
            FACT_CHECK_IMAGE_URL,
            params={"imageUri": safe_url, "key": api_key, "pageSize": max(1, min(int(page_size), 10))},
            timeout=API_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        data = resp.json()
        parsed = []
        for r in data.get("results", []) or []:
            claim = r.get("claim", {})
            if claim:
                parsed.extend(_parse_claims_response({"claims": [claim]}))
    except requests.RequestException as exc:
        return {
            "status": "error",
            "message": f"Fact Check image search failed ({type(exc).__name__}).",
            "results": [],
        }

    if not parsed:
        return {
            "status": "no_matching_fact_check",
            "message": "No matching fact-check record found for this image URL.",
            "results": [],
        }
    return {"status": "ok", "message": f"Found {len(parsed)} fact-check record(s) linked to similar image(s).", "results": parsed}
