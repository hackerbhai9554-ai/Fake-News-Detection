"""
TruthLens AI — Phase 4: Image Similarity, Reuse Detection & Quick Forensics
===========================================================================

Combines:
  1. Perceptual-hash duplicate / near-duplicate lookup against a local registry
     of previously analyzed images (upgraded to SQLAlchemy DB lookup in Phase 5!).
  2. Lightweight OpenCV quality/forensic indicators (sharpness via Laplacian
     variance, basic JPEG Error Level Analysis delta — strictly informational!).
  3. Optional Google Fact Check Tools `claims:imageSearch` lookup for publicly
     accessible SSRF-validated image URLs.

Always explains limitations clearly — NEVER declares an image "fake" from
metadata or heuristic indicators alone!
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import PROJECT_ROOT
from backend.fact_check.search import search_fact_checks_by_image_url
from backend.image_verification.hashing import (
    compute_perceptual_hashes,
    hamming_distance,
    similarity_score_from_distance,
)
from backend.image_verification.metadata import LIMITATIONS_NOTE, extract_image_metadata, validate_and_load_image

DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "datasets" / "image_hash_registry.json"


def _compute_ela_and_sharpness(image_bytes: bytes) -> Dict[str, Any]:
    """
    Informational OpenCV/Pillow image statistics:
      - `laplacian_sharpness`: low values can indicate heavy blur or low-res screenshots
      - `ela_mean_diff` / `ela_max_diff`: JPEG re-compression residual (informational only —
        uniform photos, screenshots, and multi-save JPEGs all shift this value!)
    """
    img = validate_and_load_image(image_bytes).convert("RGB")
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Lightweight ELA against quality=90 JPEG re-save
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    resaved = np.array(Image.open(buf).convert("RGB"))
    diff = np.abs(arr.astype(np.float32) - resaved.astype(np.float32))
    return {
        "laplacian_sharpness": round(sharpness, 2),
        "ela_mean_diff": round(float(diff.mean()), 3),
        "ela_max_diff": round(float(diff.max()), 2),
        "interpretation": (
            "Informational signal only. Elevated ELA variance can come from normal JPEG "
            "re-saving, text overlays, or compression — never treat it alone as proof of tampering."
        ),
    }


def _load_registry(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_registry(path: Path, entries: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def find_similar_images(
    phash: str,
    existing_hashes: List[Dict[str, Any]],
    max_distance: int = 16,
) -> List[Dict[str, Any]]:
    """Return matches sorted by highest perceptual similarity (lowest Hamming distance)."""
    matches = []
    for rec in existing_hashes:
        other = rec.get("phash")
        if not other:
            continue
        dist = hamming_distance(phash, other)
        if dist <= max_distance:
            if dist == 0:
                match_type = "Exact perceptual match"
            elif dist <= 8:
                match_type = "Near-duplicate (likely resized/recompressed copy)"
            else:
                match_type = "Visually similar image"
            matches.append({
                "label": rec.get("label", "Previously analyzed image"),
                "phash": other,
                "hamming_distance": dist,
                "similarity_score": similarity_score_from_distance(dist),
                "match_type": match_type,
                "recorded_at": rec.get("recorded_at"),
            })
    matches.sort(key=lambda m: m["hamming_distance"])
    return matches[:10]


def verify_image(
    image_bytes: bytes,
    filename: str = "upload",
    image_url: Optional[str] = None,
    register_hash: bool = False,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    extra_known_hashes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Full Phase 4 image verification report."""
    metadata = extract_image_metadata(image_bytes, filename=filename)
    hashes = compute_perceptual_hashes(image_bytes)
    forensics = _compute_ela_and_sharpness(image_bytes)

    known = list(extra_known_hashes) if extra_known_hashes is not None else _load_registry(registry_path)
    similar = find_similar_images(hashes["phash"], known, max_distance=16)

    if register_hash:
        entries = _load_registry(registry_path)
        if not any(e.get("sha256") == metadata["sha256"] for e in entries):
            entries.append({
                "label": filename[:100],
                "sha256": metadata["sha256"],
                "phash": hashes["phash"],
                "dhash": hashes["dhash"],
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            })
            _save_registry(registry_path, entries[-500:])

    reverse_fact_check = None
    if image_url:
        reverse_fact_check = search_fact_checks_by_image_url(image_url)

    reuse_flag = any(m["hamming_distance"] <= 8 for m in similar)
    return {
        "metadata": metadata,
        "hashes": hashes,
        "similarity": {
            "compared_against_count": len(known),
            "possible_reuse_detected": reuse_flag,
            "matches": similar,
        },
        "forensic_signals": forensics,
        "reverse_fact_check": reverse_fact_check,
        "summary": (
            "Matching or near-duplicate image found in prior records — verify original publication context and date."
            if reuse_flag
            else "No duplicate match found in local records. Consider checking reverse-image search tools for broader web history."
        ),
        "limitations": LIMITATIONS_NOTE,
    }
