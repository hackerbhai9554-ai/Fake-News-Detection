"""
TruthLens AI — Phase 3: Hindi & Multilingual Text Preprocessing
===============================================================

Critical Devanagari NLP rule:
  NEVER use ASCII-only regexes like `re.sub(r'[^a-zA-Z0-9]', ' ', text)` on Hindi!
  Devanagari relies on Unicode combining vowel marks (matras, e.g., ा ि ी ु ू े ै ो ौ),
  halant/virama (्), anusvara (ं), and chandrabindu (ँ) inside U+0900..U+097F.
  Stripping them destroys the words completely!

This module safely performs:
  1. Unicode NFC normalization (consistent canonical Devanagari representation)
  2. Removal of zero-width joiners/non-joiners (ZWJ/ZWNJ), BOM, HTML, and URLs
  3. Removal of Hindi danda (।, ॥) and ASCII punctuation while keeping Devanagari,
     Latin letters (for code-mixed Hinglish), and digits
  4. Optional Hindi stopword removal (keeping Hindi NEGATION words: नहीं, न, मत, ना, कभी)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Set

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ZW_RE = re.compile(r"[\u200B-\u200F\uFEFF]")
_MULTISPACE_RE = re.compile(r"\s+")
# Keep Devanagari block (U+0900..U+097F), ASCII letters/digits, and whitespace
# Strip Devanagari danda (U+0964) & double danda (U+0965) separately as sentence punctuation.
_NON_KEEP_RE = re.compile(r"[^\u0900-\u0963\u0966-\u097Fa-zA-Z0-9\s]")

# Standard Hindi stopwords (sourced from classic Indic NLP stopword lists)
HINDI_STOPWORDS: Set[str] = {
    "अंदर", "अत", "अपना", "अपनी", "अपने", "अभी", "आदि", "आप", "इत्यादि", "इन",
    "इनका", "इन्हीं", "इन्हें", "इन्हों", "इस", "इसका", "इसकी", "इसके", "इसमें",
    "इसी", "इसे", "उन", "उनका", "उनकी", "उनके", "उनको", "उन्हीं", "उन्हें",
    "उन्हों", "उस", "उसके", "उसको", "उसकी", "उसमें", "उसी", "उसे", "एक", "एवं",
    "एस", "ऐसे", "और", "कई", "कर", "करता", "करते", "करती", "करना", "करने",
    "कहा", "का", "काफी", "कि", "कितना", "किन्हें", "किन्हों", "किया", "किर",
    "किस", "किसी", "किसे", "की", "कुछ", "कुल", "के", "को", "कोई", "कौन",
    "कौनसा", "गया", "गयी", "गये", "घर", "जब", "जहाँ", "जा", "जितना", "जिन",
    "जिन्हें", "जिन्हों", "जिस", "जिसे", "जीधर", "जैसा", "जैसे", "जो", "तक",
    "तब", "तरह", "तिन", "तिन्हें", "तिन्हों", "तिस", "तिसे", "तो", "था", "थी",
    "थे", "दबारा", "दिया", "दुसरा", "दूसरे", "दो", "द्वारा", "नहीं", "ना", "निहायत",
    "नीचे", "ने", "पर", "पहले", "पूरा", "पे", "फिर", "बनी", "बही", "बहुत",
    "बाद", "बाला", "बिलकुल", "भी", "भीतर", "मगर", "मानो", "मे", "में", "यदि",
    "यह", "यहाँ", "यही", "या", "यिह", "ये", "रखें", "रहा", "रहे", "रही", "लिए",
    "लिये", "लेकिन", "व", "वगैरह", "वर्ग", "वह", "वहाँ", "वहीं", "वाले", "वुह",
    "वे", "सकता", "सकते", "सकती", "सबसे", "सभी", "साथ", "साबुत", "साभ", "सारा",
    "से", "सो", "ही", "हुआ", "हुई", "हुए", "है", "हैं", "हो", "होता", "होती",
    "होते", "होना", "होने",
}

# Preserve negations because they flip factual truthfulness!
HINDI_NEGATIONS: Set[str] = {"नहीं", "न", "मत", "ना", "कभी", "बिना", "no", "not", "never"}
HINDI_FILTER_STOPWORDS: Set[str] = HINDI_STOPWORDS - HINDI_NEGATIONS


def normalize_hindi_for_dedup(text: str) -> str:
    """Canonical form used strictly to detect exact/near duplicates across splits."""
    s = unicodedata.normalize("NFC", str(text or ""))
    s = _ZW_RE.sub("", s)
    s = _URL_RE.sub(" ", s)
    s = _NON_KEEP_RE.sub(" ", s).lower()
    return _MULTISPACE_RE.sub(" ", s).strip()


def clean_hindi_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Clean Hindi or Hindi-English code-mixed text while keeping Devanagari matras,
    numbers, Latin words, and negations intact.
    """
    if text is None:
        return ""
    s = str(text)
    s = unicodedata.normalize("NFC", s)
    s = _ZW_RE.sub("", s)
    s = _HTML_RE.sub(" ", s)
    s = _URL_RE.sub(" urltoken ", s)
    s = _NON_KEEP_RE.sub(" ", s)
    # Lowercase only affects Latin characters (Devanagari is caseless)
    s = s.lower()
    s = _MULTISPACE_RE.sub(" ", s).strip()

    if remove_stopwords:
        tokens = [t for t in s.split() if t not in HINDI_FILTER_STOPWORDS]
        return " ".join(tokens)
    return s


if __name__ == "__main__":
    sample = "ब्रेकिंग न्यूज़! सरकार ने सभी नागरिकों को ₹50 लाख मुफ्त देने का ऐलान नहीं किया।"
    print("RAW  :", sample)
    print("CLEAN:", clean_hindi_text(sample))
