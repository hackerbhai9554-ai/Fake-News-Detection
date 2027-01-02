"""
TruthLens AI — Phase 3: Automatic Language Detection (EN / HI / Hinglish)
=========================================================================

Zero-latency, offline, deterministic language detector designed specifically
for Indian news & social media claims:

  - Detects **Hindi (`hi`)** via Devanagari Unicode block (U+0900..U+097F).
  - Detects **English (`en`)** via Latin script.
  - Detects **Hindi-English Code-Mixed / Hinglish (`hi-en`)** in two cases:
      1. Mixed script (both Devanagari and substantial Latin characters).
      2. Romanized Hindi (Latin script containing common Hindi grammar/function
         words such as 'hai', 'nahi', 'kya', 'mein', 'sarkar', 'desh', 'ka', 'ki').

Why not rely solely on `langdetect`?
  Standard `langdetect` is non-deterministic and struggles badly on short
  headlines and code-mixed Hinglish text! Combining script ratios with lexical
  function-word checks gives reliable, reproducible, instant detection.
"""

from __future__ import annotations

import re
from typing import Any, Dict

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z]+")

# High-precision Romanized Hindi function & news-domain words (NOT common English words!)
_ROMAN_HI_MARKERS = {
    "hai", "hain", "tha", "thi", "the", "hoga", "hogi", "huye", "hui", "hua",
    "nahi", "nahin", "nhi", "kya", "kyu", "kyun", "kaise", "kaha", "kahan",
    "kab", "kaun", "koi", "kuch", "bahut", "bohot", "mein", "me", "aur",
    "par", "lekin", "magar", "agar", "jab", "tab", "ab", "bhi", "hi",
    "sarkar", "desh", "bharat", "pradhanmantri", "mantri", "yojana", "muft",
    "karod", "rupaye", "rupees", "lakh", "sabhi", "logo", "logon", "janata",
    "chunav", "khabar", "sach", "jhoot", "afwah", "dava", "daava", "karna",
    "karni", "karne", "kiya", "diye", "dene", "milega", "milenge", "raha",
    "rahi", "rahe", "gaya", "gayi", "gaye", "liye", "apne", "unka", "unke",
    "uska", "iske", "yeh", "woh", "sirf", "wala", "wali", "wale", "baat",
}

# Remove tokens that are extremely common English words ("the", "me", "hi", "par")
_ROMAN_HI_STRICT = _ROMAN_HI_MARKERS - {"the", "me", "hi", "par"}

_LANG_LABELS = {
    "en": "English",
    "hi": "Hindi (Devanagari)",
    "hi-en": "Hindi-English Mixed (Hinglish)",
    "unknown": "Unknown / Insufficient Script",
}


def detect_language(text: str) -> Dict[str, Any]:
    """
    Detect language among 'en', 'hi', 'hi-en', or 'unknown'.

    Returns structured metadata including script ratios, confidence estimate,
    and which ML model pipeline TruthLens AI should route the text to.
    """
    s = (text or "").strip()
    dev_count = len(_DEVANAGARI_RE.findall(s))
    lat_count = len(_LATIN_RE.findall(s))
    total_alpha = dev_count + lat_count

    if total_alpha == 0:
        return {
            "language": "unknown",
            "language_name": _LANG_LABELS["unknown"],
            "devanagari_ratio": 0.0,
            "latin_ratio": 0.0,
            "roman_hindi_markers": [],
            "confidence": 0.0,
            "recommended_model": "liar2",
        }

    dev_ratio = dev_count / total_alpha
    lat_ratio = lat_count / total_alpha

    # Find Romanized Hindi markers when Latin characters are present
    latin_tokens = [t.lower() for t in _WORD_RE.findall(s)]
    matched_hi = sorted({t for t in latin_tokens if t in _ROMAN_HI_STRICT})
    roman_hi_share = (
        sum(1 for t in latin_tokens if t in _ROMAN_HI_STRICT) / max(len(latin_tokens), 1)
        if latin_tokens else 0.0
    )

    if dev_ratio >= 0.70:
        lang = "hi"
        conf = round(min(0.99, 0.75 + 0.24 * dev_ratio), 3)
        route = "hindi"
    elif dev_ratio >= 0.15 and lat_ratio >= 0.15:
        lang = "hi-en"
        conf = round(min(0.95, 0.65 + 0.30 * min(dev_ratio, lat_ratio) * 2), 3)
        route = "hindi" if dev_ratio >= 0.45 else "multilingual"
    elif len(matched_hi) >= 2 and roman_hi_share >= 0.18:
        lang = "hi-en"
        conf = round(min(0.90, 0.55 + roman_hi_share * 0.50), 3)
        route = "multilingual"
    else:
        lang = "en"
        conf = round(min(0.99, 0.75 + 0.24 * lat_ratio), 3)
        route = "english"

    return {
        "language": lang,
        "language_name": _LANG_LABELS[lang],
        "devanagari_ratio": round(dev_ratio, 4),
        "latin_ratio": round(lat_ratio, 4),
        "roman_hindi_markers": matched_hi[:8],
        "confidence": conf,
        "recommended_model": route,
    }


if __name__ == "__main__":
    samples = [
        "BREAKING: Scientists discover new renewable battery breakthrough.",
        "सरकार ने कल से हर नागरिक को 50 लाख रुपये मुफ्त देने की घोषणा की।",
        "Breaking खबर: मोदी सरकार ne free 50 lakh scheme launch की है!",
        "Aaj sarkar ne sabhi logo ko muft 50 lakh dene ka bada daava kiya hai",
    ]
    for sample in samples:
        print(detect_language(sample), "->", sample[:60])
