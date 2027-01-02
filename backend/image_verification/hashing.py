"""
TruthLens AI — Phase 4: Perceptual Hashing (pHash, dHash, aHash)
================================================================

Why perceptual hashes instead of SHA-256?
  SHA-256 changes COMPLETELY if even 1 pixel is resized, recompressed, or cropped.
  Perceptual hashes (`pHash` via DCT frequency structure) stay nearly identical
  for resized/recompressed copies of the same news photo — letting us spot
  recycled/re-circulated images reliably!
"""

from __future__ import annotations

from typing import Dict

import imagehash

from backend.image_verification.metadata import validate_and_load_image


def compute_perceptual_hashes(image_bytes: bytes) -> Dict[str, str]:
    """Compute pHash, dHash, and aHash (64-bit hex strings) for an uploaded image."""
    img = validate_and_load_image(image_bytes)
    rgb = img.convert("RGB")
    return {
        "phash": str(imagehash.phash(rgb)),
        "dhash": str(imagehash.dhash(rgb)),
        "ahash": str(imagehash.average_hash(rgb)),
    }


def hamming_distance(hash_hex_a: str, hash_hex_b: str) -> int:
    """Compute bit-level Hamming distance between two ImageHash hex strings."""
    ha = imagehash.hex_to_hash(hash_hex_a)
    hb = imagehash.hex_to_hash(hash_hex_b)
    return int(ha - hb)


def similarity_score_from_distance(distance: int, hash_bits: int = 64) -> float:
    """Convert Hamming distance (0..64) into an intuitive similarity score (0.0..1.0)."""
    return round(max(0.0, 1.0 - (distance / float(hash_bits))), 4)
