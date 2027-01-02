"""
TruthLens AI — Phase 4: Evidence Ranker & Verdict Categorizer
=============================================================

Ranks real retrieved fact-check records by Unicode-safe lexical/TF-IDF cosine
similarity against the submitted claim (supporting both English and Hindi!) and
maps ORIGINAL publisher verdicts cautiously into TruthLens AI's 4 categories:

  - Supported by available evidence
  - Contradicted by available evidence
  - Mixed or conflicting evidence
  - Insufficient evidence

Always preserves the ORIGINAL publisher's rating verbatim separately from
TruthLens AI's aggregated interpretation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.fact_check.claim_extractor import extract_claims
from backend.fact_check.search import search_fact_checks

# Cautious regex mapping for common publisher textual ratings (English + Hindi)
_FALSE_PAT = re.compile(
    r"\b(false|fake|pants\s*on\s*fire|fabricated|hoax|debunked|incorrect|untrue|altered|manipulated|scam|misattributed|satire)\b|"
    r"(फ़र्ज़ी|फर्जी|झूठ|गलत|भ्रामक|असत्य|छेड़छाड़|एडिटेड)",
    re.IGNORECASE,
)
_TRUE_PAT = re.compile(
    r"\b(true|accurate|correct|verified|confirmed|real|authentic|mostly\s+true)\b|"
    r"(सच|सही|सत्य|प्रमाणित|असली)",
    re.IGNORECASE,
)
_MIXED_PAT = re.compile(
    r"\b(half\s*true|mixed|partly|partially|misleading|missing\s+context|out\s+of\s+context|unproven|unverified|disputed|exaggerated|mostly\s+false|barely\s+true)\b|"
    r"(आंशिक|संदर्भ\s*से\s*बाहर|अप्रमाणित|अधूरा)",
    re.IGNORECASE,
)


def classify_publisher_verdict(verdict: str) -> str:
    """Map one original publisher rating string into a coarse stance bucket."""
    v = (verdict or "").strip()
    if _MIXED_PAT.search(v):
        return "mixed"
    if _FALSE_PAT.search(v):
        return "contradicted"
    if _TRUE_PAT.search(v):
        return "supported"
    return "unclear"


def rank_evidence(claim: str, records: List[Dict[str, Any]], min_similarity: float = 0.08) -> List[Dict[str, Any]]:
    """Rank retrieved fact-check records by TF-IDF cosine similarity (EN + HI safe)."""
    if not records:
        return []

    corpus = [claim] + [
        f"{r.get('matched_claim', '')} {r.get('review_title', '')}".strip()
        for r in records
    ]
    vec = TfidfVectorizer(
        token_pattern=r"[\u0900-\u097Fa-zA-Z0-9]{2,}",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    try:
        mat = vec.fit_transform(corpus)
        sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
    except ValueError:
        sims = [0.0] * len(records)

    ranked = []
    for rec, sim in zip(records, sims):
        score = round(float(sim), 4)
        stance = classify_publisher_verdict(rec.get("source_verdict", ""))
        ranked.append({
            **rec,
            "relevance_score": score,
            "stance_bucket": stance,
        })

    ranked.sort(key=lambda r: r["relevance_score"], reverse=True)
    # Keep matches meeting minimum relevance (or top 3 lightly labeled if all are low)
    strong = [r for r in ranked if r["relevance_score"] >= min_similarity]
    return strong if strong else ranked[:3]


def summarize_evidence_category(ranked: List[Dict[str, Any]], min_top_relevance: float = 0.15) -> str:
    """Aggregate high-relevance publisher stances into TruthLens's 4 evidence categories."""
    relevant = [r for r in ranked if r.get("relevance_score", 0.0) >= min_top_relevance]
    if not relevant:
        return "Insufficient evidence"

    stances = {r["stance_bucket"] for r in relevant if r["stance_bucket"] != "unclear"}
    if not stances:
        return "Insufficient evidence"
    if "mixed" in stances or ("supported" in stances and "contradicted" in stances):
        return "Mixed or conflicting evidence"
    if stances == {"contradicted"}:
        return "Contradicted by available evidence"
    if stances == {"supported"}:
        return "Supported by available evidence"
    return "Insufficient evidence"


def run_fact_check_pipeline(text: str, language_code: str | None = None, max_claims: int = 2) -> Dict[str, Any]:
    """
    End-to-end fact-checking pipeline:
      1. Extract top factual claims from text (EN or HI)
      2. Query Google Fact Check Tools API for each claim
      3. Deduplicate & rank retrieved evidence by semantic/lexical relevance
      4. Assign one of the 4 evidence categories (never inventing evidence!)
    """
    claims = extract_claims(text, max_claims=max_claims)
    if not claims:
        return {
            "status": "no_claims_extracted",
            "evidence_category": "Insufficient evidence",
            "extracted_claims": [],
            "evidence": [],
            "message": "No check-worthy factual claims could be extracted from the input.",
        }

    all_records: List[Dict[str, Any]] = []
    seen_urls = set()
    statuses = []
    messages = []

    for c in claims:
        res = search_fact_checks(c["claim"], language_code=language_code)
        statuses.append(res["status"])
        if res.get("message"):
            messages.append(res["message"])
        for rec in res.get("results", []):
            key = (rec.get("source_url", ""), rec.get("matched_claim", ""))
            if key not in seen_urls:
                seen_urls.add(key)
                all_records.append(rec)

    if not all_records:
        # Distinguish API-key missing vs network error vs legitimately zero results
        if "api_key_not_configured" in statuses:
            final_status = "api_key_not_configured"
        elif "error" in statuses and "no_matching_fact_check" not in statuses:
            final_status = "error"
        else:
            final_status = "no_matching_fact_check"
        return {
            "status": final_status,
            "evidence_category": "Insufficient evidence",
            "extracted_claims": claims,
            "evidence": [],
            "message": messages[0] if messages else "No matching fact-check found.",
            "note": "Absence of retrieved fact-checks is NOT proof that a claim is true or false.",
        }

    ranked = rank_evidence(claims[0]["claim"], all_records)
    category = summarize_evidence_category(ranked)
    return {
        "status": "ok",
        "evidence_category": category,
        "extracted_claims": claims,
        "evidence": ranked[:8],
        "message": f"Retrieved and ranked {len(ranked)} published fact-check record(s).",
        "note": "Publisher verdicts below belong to the cited external fact-checking organizations, separate from TruthLens AI's ML prediction.",
    }
