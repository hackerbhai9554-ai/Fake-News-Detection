"""
TruthLens AI — Phase 4: Factual Claim Extractor (English & Hindi)
=================================================================

Splits a headline or news article into candidate sentences (handling English `.?!`
AND Devanagari danda `।` / `॥`) and ranks the most **check-worthy factual claims**
using transparent linguistic signals:
  - Quantitative numbers, percentages, money (`₹`, `$`, `%`, `lakh`, `crore`, `million`, `लाख`, `करोड़`)
  - Dates & years (`2020..2030`, month names)
  - Official / verifiable action verbs (`announced`, `banned`, `confirmed`, `signed`, `घोषणा`, `दावा`, `प्रतिबंध`, `मंजूरी`)
  - Named-entity proxies (capitalized words inside a sentence)

Never invents or rewrites facts — always returns verbatim spans from user input.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

_SENT_SPLIT_RE = re.compile(r"(?<=[.?!।॥])\s+|\n+")
_NUMBER_RE = re.compile(r"(\d[\d,\.]*|%|₹|\$|lakh|crore|million|billion|trillion|लाख|करोड़|अरब)", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec|जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)\b",
    re.IGNORECASE,
)
_CLAIM_VERBS_RE = re.compile(
    r"\b(announces?|announced|bans?|banned|proves?|proved|confirms?|confirmed|orders?|ordered|"
    r"launches?|launched|signs?|signed|arrested|died|discovered|approved|rejected|killed|paid|"
    r"free|mandatory|dead|cancels?|cancelled|wins?|won|lost)\b|"
    r"(घोषणा|ऐलान|दावा|प्रतिबंध|मंजूरी|मुफ्त|मुफ़्त|गिरफ्तार|निधन|मौत|आदेश|खोज|फर्जी|वायरल|रद्द)",
    re.IGNORECASE,
)
_CAP_ENTITY_RE = re.compile(r"(?<!^)\b[A-Z][a-z]{2,}\b")


def _score_sentence(sent: str) -> float:
    score = 0.0
    words = sent.split()
    wc = len(words)
    if wc < 4 or wc > 60:
        return 0.0

    # Reward crisp claim-length sentences
    score += 1.0 if 6 <= wc <= 28 else 0.4
    if _NUMBER_RE.search(sent):
        score += 2.2
    if _YEAR_RE.search(sent) or _MONTH_RE.search(sent):
        score += 1.2
    if _CLAIM_VERBS_RE.search(sent):
        score += 1.8
    cap_entities = len(_CAP_ENTITY_RE.findall(sent))
    score += min(cap_entities * 0.4, 1.6)
    return round(score, 2)


def extract_claims(text: str, max_claims: int = 3) -> List[Dict[str, Any]]:
    """Extract up to `max_claims` check-worthy verbatim claims from English/Hindi text."""
    raw = (text or "").strip()
    if not raw:
        return []

    parts = [p.strip() for p in _SENT_SPLIT_RE.split(raw) if len(p.strip()) >= 15]
    if not parts:
        return [{"claim": raw[:280], "checkworthiness_score": 1.0, "has_numbers": bool(_NUMBER_RE.search(raw))}]

    scored = []
    seen = set()
    for p in parts:
        norm = p.lower().strip()
        if norm in seen:
            continue
        seen.add(norm)
        sc = _score_sentence(p)
        if sc > 0:
            scored.append({
                "claim": p[:280],
                "checkworthiness_score": sc,
                "has_numbers": bool(_NUMBER_RE.search(p)),
                "has_date": bool(_YEAR_RE.search(p) or _MONTH_RE.search(p)),
            })

    scored.sort(key=lambda x: x["checkworthiness_score"], reverse=True)
    if not scored:
        return [{"claim": parts[0][:280], "checkworthiness_score": 1.0, "has_numbers": False, "has_date": False}]
    return scored[:max_claims]
