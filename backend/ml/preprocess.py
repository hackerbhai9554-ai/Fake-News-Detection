"""
TruthLens AI — Phase 1: Text Preprocessing & Leak-Free Dataset Preparation
==========================================================================

This module prepares two real, public English research datasets WITHOUT blindly
merging incompatible label definitions:

1. LIAR2 (chengxuphd/liar2, Apache-2.0 License)
   - ~23,000 PolitiFact statements with 6-class truthfulness labels:
       0 = pants-fire, 1 = false, 2 = barely-true,
       3 = half-true,  4 = mostly-true, 5 = true
   - Binary mapping (clearly documented & reversible because we keep `orig_label`):
       binary_label = 1 (Misleading / False)   for orig_label in {0, 1, 2}
       binary_label = 0 (Mostly True / Real)   for orig_label in {3, 4, 5}
   - Leakage prevention:
       * Excludes `justification` (post-verdict fact-checker explanation).
       * Excludes `true_counts` .. `pants_on_fire_counts` (speaker scorecard).
       * Removes duplicate normalized statements inside & across splits.
       * Uses text-only input (`statement`) so the model works on arbitrary user input.

2. FakeNewsNet (KaiDMML/FakeNewsNet — PolitiFact & GossipCop headlines)
   - News article headlines (`title`) + source URL (`news_url`/`url`) + binary label.
   - Binary mapping:
       binary_label = 1 (Fake)
       binary_label = 0 (Real)
   - Unseen-publisher generalization split:
       * Extracts the publisher domain from each URL.
       * Uses `GroupShuffleSplit` grouped by publisher domain so websites seen in
         training do NOT appear in the validation or test sets.

Why keep them separate?
- LIAR2 contains short political *claims* graded on a 6-point scale.
- FakeNewsNet contains web news *headlines* (political + celebrity/entertainment).
- Merging them blindly teaches shortcut topic bias instead of truthfulness signals.
"""

from __future__ import annotations

import json
import re
import string
import sys
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import urlparse

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, EN_RAW_DIR

# Optional NLTK preprocessing (gracefully falls back to built-in rules if corpora
# are not yet downloaded locally).
try:
    import nltk
    _local_nltk = PROJECT_ROOT / ".nltk_data"
    if _local_nltk.exists() and str(_local_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(_local_nltk))
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    _STOPWORDS = set(stopwords.words("english"))
    _LEMMATIZER = WordNetLemmatizer()
    _ = _LEMMATIZER.lemmatize("testing")  # trigger corpus load check eagerly
    _NLTK_READY = True
except Exception:
    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
        "were", "will", "with", "this", "these", "those", "or", "but", "if",
        "their", "there", "been", "being", "had", "have", "do", "does", "did",
    }
    _LEMMATIZER = None
    _NLTK_READY = False


LIAR2_LABEL_NAMES: Dict[int, str] = {
    0: "pants-fire",
    1: "false",
    2: "barely-true",
    3: "half-true",
    4: "mostly-true",
    5: "true",
}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_PATTERN = re.compile(r"<[^>]+>")
_MULTISPACE_PATTERN = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation.replace("'", ""))


def download_nltk_data() -> None:
    """Download required NLTK corpora if not already present (optional)."""
    try:
        import nltk
        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
    except Exception as exc:
        print(f"[preprocess] Warning: could not download NLTK data ({exc}). Using fallback.")


def normalize_for_dedup(text: str) -> str:
    """Aggressive canonical form used only for duplicate detection across splits."""
    text = str(text).lower().strip()
    text = _URL_PATTERN.sub(" ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return _MULTISPACE_PATTERN.sub(" ", text).strip()


def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """
    Clean and normalize English news/claim text consistently for BOTH training
    and inference (calling the exact same function avoids train-serve skew).

    NOTE: We keep negation words ('not', 'no', 'never', 'nor') even when removing
    stopwords because negations flip the meaning of a factual claim!
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    s = str(text)
    s = _HTML_PATTERN.sub(" ", s)
    s = _URL_PATTERN.sub(" urltoken ", s)
    s = s.lower()
    # Keep numbers and basic apostrophes (e.g., "didn't", "90") since numeric claims matter
    s = s.translate(_PUNCT_TABLE)
    s = s.replace("'", "")
    s = _MULTISPACE_PATTERN.sub(" ", s).strip()

    tokens = s.split()
    negations = {"no", "not", "nor", "never", "none", "nothing", "neither", "nobody", "nowhere"}

    if remove_stopwords:
        tokens = [t for t in tokens if (t not in _STOPWORDS) or (t in negations)]

    if lemmatize and _LEMMATIZER is not None:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def extract_domain(url: str) -> str:
    """Extract normalized root hostname from a URL for unseen-publisher splitting."""
    if not url or (isinstance(url, float) and pd.isna(url)):
        return "unknown"
    raw = str(url).strip()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    try:
        host = urlparse(raw).netloc.lower()
        host = host.split(":")[0]
        if host.startswith("www."):
            host = host[4:]
        return host or "unknown"
    except Exception:
        return "unknown"


def prepare_liar2() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load, inspect, deduplicate, clean, and save LIAR2 splits without leakage."""
    raw_dir = EN_RAW_DIR / "liar2"
    out_dir = EN_PROCESSED_DIR / "liar2"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: dict = {
        "dataset": "LIAR2",
        "source": "https://huggingface.co/datasets/chengxuphd/liar2",
        "license": "Apache-2.0",
        "label_mapping": {
            "0_mostly_true_supported": [3, 4, 5],
            "1_misleading_false": [0, 1, 2],
        },
        "excluded_leaky_columns": [
            "justification",
            "true_counts",
            "mostly_true_counts",
            "half_true_counts",
            "mostly_false_counts",
            "false_counts",
            "pants_on_fire_counts",
        ],
        "nltk_enabled": _NLTK_READY,
        "splits": {},
    }

    frames = {}
    for split_name, fname in [("train", "train.csv"), ("valid", "valid.csv"), ("test", "test.csv")]:
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw LIAR2 file: {path}")
        df = pd.read_csv(path)
        raw_count = len(df)
        missing_stmt = int(df["statement"].isna().sum())
        missing_label = int(df["label"].isna().sum())

        # Keep ONLY safe, non-leaky columns
        keep_cols = [c for c in ("id", "statement", "label", "date", "subject", "speaker", "context") if c in df.columns]
        df = df[keep_cols].copy()
        df = df.dropna(subset=["statement", "label"])
        df["orig_label"] = df["label"].astype(int)
        df["orig_label_name"] = df["orig_label"].map(LIAR2_LABEL_NAMES)
        # Binary label: 1 = false/misleading (0,1,2), 0 = half-true/mostly-true/true (3,4,5)
        df["binary_label"] = (df["orig_label"] <= 2).astype(int)
        # Strict extreme subset flag (excludes borderline barely-true=2 & half-true=3)
        df["is_clear_label"] = df["orig_label"].isin([0, 1, 4, 5]).astype(int)

        df["text"] = df["statement"].astype(str).str.strip()
        df["dedup_key"] = df["text"].map(normalize_for_dedup)
        df = df[df["dedup_key"].str.len() >= 10]
        df = df.drop_duplicates(subset=["dedup_key"], keep="first")

        df["clean_text"] = df["text"].map(clean_text)
        df = df[df["clean_text"].str.len() >= 3]
        df["word_count"] = df["text"].str.split().str.len()
        df["split"] = split_name

        # Parse publication date for temporal documentation (errors='coerce' for messy strings)
        if "date" in df.columns:
            df["parsed_date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")

        frames[split_name] = df
        stats["splits"][split_name] = {
            "raw_rows": raw_count,
            "missing_statement": missing_stmt,
            "missing_label": missing_label,
            "after_within_split_dedup": len(df),
        }

    # Cross-split deduplication: train takes priority; remove any exact/normalized
    # overlap from valid and test so test metrics can NEVER benefit from memorization.
    train_keys = set(frames["train"]["dedup_key"])
    before_valid = len(frames["valid"])
    frames["valid"] = frames["valid"][~frames["valid"]["dedup_key"].isin(train_keys)].copy()
    valid_overlap = before_valid - len(frames["valid"])

    seen_keys = train_keys | set(frames["valid"]["dedup_key"])
    before_test = len(frames["test"])
    frames["test"] = frames["test"][~frames["test"]["dedup_key"].isin(seen_keys)].copy()
    test_overlap = before_test - len(frames["test"])

    stats["cross_split_overlap_removed"] = {
        "valid_removed": valid_overlap,
        "test_removed": test_overlap,
    }

    for split_name, df in frames.items():
        # Save without raw leaky columns
        save_cols = [
            c for c in (
                "id", "text", "clean_text", "orig_label", "orig_label_name",
                "binary_label", "is_clear_label", "word_count", "date", "parsed_date",
                "subject", "speaker", "context", "split",
            )
            if c in df.columns
        ]
        df[save_cols].to_csv(out_dir / f"{split_name}.csv", index=False)
        vc = df["binary_label"].value_counts().to_dict()
        orig_vc = df["orig_label_name"].value_counts().to_dict()
        date_range = None
        if "parsed_date" in df.columns and df["parsed_date"].notna().any():
            date_range = {
                "min": str(df["parsed_date"].min().date()),
                "max": str(df["parsed_date"].max().date()),
            }
        stats["splits"][split_name].update({
            "final_rows": len(df),
            "binary_class_counts": {str(k): int(v) for k, v in sorted(vc.items())},
            "orig_class_counts": {k: int(v) for k, v in orig_vc.items()},
            "avg_word_count": round(float(df["word_count"].mean()), 2),
            "date_range": date_range,
        })

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return frames["train"], frames["valid"], frames["test"], stats


def prepare_fakenewsnet() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Load FakeNewsNet (PolitiFact + GossipCop), deduplicate headlines, extract
    publisher domain, and create leak-free UNSEEN-PUBLISHER splits via GroupShuffleSplit.
    """
    raw_dir = EN_RAW_DIR / "fakenewsnet"
    out_dir = EN_PROCESSED_DIR / "fakenewsnet"
    out_dir.mkdir(parents=True, exist_ok=True)

    file_specs = [
        ("politifact_fake.csv", "politifact", 1),
        ("politifact_real.csv", "politifact", 0),
        ("gossipcop_fake.csv", "gossipcop", 1),
        ("gossipcop_real.csv", "gossipcop", 0),
    ]

    parts = []
    raw_counts = {}
    for fname, source_name, label in file_specs:
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw FakeNewsNet file: {path}")
        df = pd.read_csv(path)
        raw_counts[fname] = len(df)
        url_col = "news_url" if "news_url" in df.columns else ("url" if "url" in df.columns else None)
        out = pd.DataFrame({
            "id": df["id"].astype(str) if "id" in df.columns else "",
            "text": df["title"].fillna("").astype(str).str.strip(),
            "url": df[url_col].fillna("").astype(str).str.strip() if url_col else "",
            "sub_source": source_name,
            "binary_label": label,
            "orig_label_name": "fake" if label == 1 else "real",
        })
        parts.append(out)

    full = pd.concat(parts, ignore_index=True)
    total_raw = len(full)

    full["domain"] = full["url"].map(extract_domain)
    full["dedup_key"] = full["text"].map(normalize_for_dedup)
    full = full[full["dedup_key"].str.len() >= 10]
    full = full.drop_duplicates(subset=["dedup_key"], keep="first")
    full["clean_text"] = full["text"].map(clean_text)
    full = full[full["clean_text"].str.len() >= 3]
    full["word_count"] = full["text"].str.split().str.len()

    # Keep track of whether domain was known or missing
    # For GroupShuffleSplit, group unknown URLs uniquely by headline key so they don't collapse into one giant group
    group_key = full.apply(
        lambda r: r["domain"] if r["domain"] != "unknown" else f"unknown_{r['dedup_key'][:16]}",
        axis=1,
    )

    # 70% train / 15% valid / 15% test grouped by publisher domain (ZERO domain leakage!)
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss_outer.split(full, full["binary_label"], groups=group_key))
    train_df = full.iloc[train_idx].copy()
    temp_df = full.iloc[temp_idx].copy()
    temp_groups = group_key.iloc[temp_idx]

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss_inner.split(temp_df, temp_df["binary_label"], groups=temp_groups))
    valid_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Verify zero normalized headline and zero known-domain overlap
    known_train_doms = set(train_df.loc[train_df["domain"] != "unknown", "domain"])
    known_test_doms = set(test_df.loc[test_df["domain"] != "unknown", "domain"])
    domain_overlap = len(known_train_doms & known_test_doms)

    train_df["split"] = "train"
    valid_df["split"] = "valid"
    test_df["split"] = "test"

    stats: dict = {
        "dataset": "FakeNewsNet",
        "source": "https://github.com/KaiDMML/FakeNewsNet",
        "license": "Academic research use (see repository README)",
        "split_strategy": "GroupShuffleSplit by publisher domain (70/15/15) — unseen publishers in valid & test",
        "raw_file_counts": raw_counts,
        "total_raw_rows": total_raw,
        "total_after_dedup": len(full),
        "unique_known_domains": int(full.loc[full["domain"] != "unknown", "domain"].nunique()),
        "known_domain_overlap_train_test": domain_overlap,
        "label_mapping": {"0": "real", "1": "fake"},
        "splits": {},
    }

    save_cols = ["id", "text", "clean_text", "url", "domain", "sub_source", "orig_label_name", "binary_label", "word_count", "split"]
    for split_name, df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        df[save_cols].to_csv(out_dir / f"{split_name}.csv", index=False)
        vc = df["binary_label"].value_counts().to_dict()
        sub_vc = df["sub_source"].value_counts().to_dict()
        stats["splits"][split_name] = {
            "final_rows": len(df),
            "binary_class_counts": {str(k): int(v) for k, v in sorted(vc.items())},
            "sub_source_counts": {k: int(v) for k, v in sub_vc.items()},
            "unique_known_domains": int(df.loc[df["domain"] != "unknown", "domain"].nunique()),
            "avg_word_count": round(float(df["word_count"].mean()), 2),
        }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return train_df, valid_df, test_df, stats


def main() -> None:
    print("[preprocess] NLTK ready:", _NLTK_READY)
    print("\n--- Preparing LIAR2 (political fact-checked claims) ---")
    _, _, _, liar_stats = prepare_liar2()
    print(json.dumps(liar_stats, indent=2))

    print("\n--- Preparing FakeNewsNet (news headlines, unseen-publisher split) ---")
    _, _, _, fnn_stats = prepare_fakenewsnet()
    print(json.dumps(fnn_stats, indent=2))
    print("\n[preprocess] Done! Processed datasets saved under:", EN_PROCESSED_DIR)


if __name__ == "__main__":
    main()
