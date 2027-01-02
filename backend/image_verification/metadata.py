"""
TruthLens AI — Phase 4: Safe Image Validation & EXIF Metadata Extraction
========================================================================

Security safeguards:
  - Allowlist formats: JPEG, PNG, WEBP, GIF (validated by Pillow decoding, NOT just filename!)
  - Max file size: 10 MB
  - Decompression bomb guard: `Image.MAX_IMAGE_PIXELS = 40_000_000`

CRITICAL EPISTEMIC RULE:
  NEVER declare an image "fake" simply because EXIF metadata is missing or edited!
  WhatsApp, Instagram, X/Twitter, and Facebook strip EXIF metadata on almost every
  uploaded photo for user privacy. Missing metadata is neutral, not proof of forgery.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any, Dict, Optional

from PIL import ExifTags, Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}
Image.MAX_IMAGE_PIXELS = 40_000_000  # guard against decompression bombs

_EDITOR_KEYWORDS = (
    "photoshop", "gimp", "canva", "lightroom", "picsart", "snapseed",
    "adobe", "affinity", "pixelmator", "coreldraw", "paint", "midjourney", "stable diffusion",
)

LIMITATIONS_NOTE = (
    "Image verification cannot conclusively prove authenticity on its own. "
    "Missing EXIF metadata is completely normal (social media apps like WhatsApp, "
    "X/Twitter, and Instagram strip metadata automatically). Editing software tags "
    "can indicate routine cropping/color correction, NOT necessarily manipulation."
)


def _rational_to_float(val) -> Optional[float]:
    try:
        return float(val)
    except Exception:
        try:
            return float(val[0]) / float(val[1])
        except Exception:
            return None


def _gps_to_decimal(coords, ref: str) -> Optional[float]:
    if not coords or len(coords) != 3:
        return None
    d = _rational_to_float(coords[0])
    m = _rational_to_float(coords[1])
    s = _rational_to_float(coords[2])
    if None in (d, m, s):
        return None
    dec = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        dec = -dec
    return round(dec, 6)


def validate_and_load_image(image_bytes: bytes) -> Image.Image:
    """Validate file size, magic bytes/decoding, and allowlisted format."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds maximum allowed size ({MAX_IMAGE_BYTES // (1024*1024)} MB).")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()  # validate integrity & magic header
        img = Image.open(io.BytesIO(image_bytes))  # re-open after verify()
        img.load()
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    fmt = (img.format or "").upper()
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format '{fmt}'. Allowed: {sorted(ALLOWED_FORMATS)}.")
    return img


def extract_image_metadata(image_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """Extract safe technical properties, SHA-256, and EXIF metadata indicators."""
    img = validate_and_load_image(image_bytes)
    sha256 = hashlib.sha256(image_bytes).hexdigest()

    exif_clean: Dict[str, Any] = {}
    gps_decimal = None
    software_val = ""
    has_exif = False

    try:
        raw_exif = img.getexif()
        if raw_exif:
            has_exif = len(raw_exif) > 0
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "Artist", "Orientation"):
                    s_val = str(value).strip()[:120]
                    exif_clean[tag_name] = s_val
                    if tag_name == "Software":
                        software_val = s_val

            # Safely inspect GPS IFD if present
            gps_ifd = raw_exif.get_ifd(0x8825) if hasattr(raw_exif, "get_ifd") else None
            if gps_ifd:
                gps_named = {ExifTags.GPSTAGS.get(k, str(k)): v for k, v in gps_ifd.items()}
                lat = _gps_to_decimal(gps_named.get("GPSLatitude"), str(gps_named.get("GPSLatitudeRef", "N")))
                lon = _gps_to_decimal(gps_named.get("GPSLongitude"), str(gps_named.get("GPSLongitudeRef", "E")))
                if lat is not None and lon is not None:
                    gps_decimal = {"latitude": lat, "longitude": lon}
    except Exception:
        pass

    editor_hint = any(k in software_val.lower() for k in _EDITOR_KEYWORDS) if software_val else False
    indicators = []
    if not has_exif:
        indicators.append("EXIF metadata is absent (common after sharing via WhatsApp, X, Instagram, or screenshots — NOT proof of fake).")
    if editor_hint:
        indicators.append(f"Software tag mentions editing tool ('{software_val}'). May be routine resizing/editing — NOT proof of manipulation.")
    if gps_decimal:
        indicators.append("Embedded GPS coordinates found (verify if location matches the news claim).")

    return {
        "filename": filename[:120],
        "format": (img.format or "").upper(),
        "mode": img.mode,
        "width": img.width,
        "height": img.height,
        "file_size_bytes": len(image_bytes),
        "sha256": sha256,
        "has_exif": has_exif,
        "exif": exif_clean,
        "gps": gps_decimal,
        "editing_software_detected": editor_hint,
        "indicators": indicators,
        "limitations": LIMITATIONS_NOTE,
    }
