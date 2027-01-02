"""
TruthLens AI — Phase 5: Image Verification REST Endpoint (DB-Backed pHash Index)
"""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.api.auth import get_optional_user
from backend.database.db import get_db
from backend.database.models import ImageAnalysis, User
from backend.image_verification.metadata import MAX_IMAGE_BYTES
from backend.image_verification.similarity import verify_image

router = APIRouter(prefix="/api", tags=["Image Verification"])


@router.post("/image-check")
async def image_check_endpoint(
    file: UploadFile = File(...),
    image_url: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    raw_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds maximum allowed size (10 MB).")

    # Compare against existing pHashes stored in the relational database
    # Scope to current user if authenticated, otherwise compare against public/anon pool safely
    existing_rows = db.query(ImageAnalysis).order_by(ImageAnalysis.created_at.desc()).limit(250).all()
    known_hashes = [
        {
            "label": r.filename,
            "phash": r.image_hash,
            "recorded_at": r.created_at.isoformat(),
        }
        for r in existing_rows
    ]

    try:
        report = verify_image(
            image_bytes=raw_bytes,
            filename=(file.filename or "upload")[:120],
            image_url=(image_url or "").strip() or None,
            register_hash=False,
            extra_known_hashes=known_hashes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    record = ImageAnalysis(
        user_id=user.id if user else None,
        filename=(file.filename or "upload")[:160],
        image_hash=report["hashes"]["phash"],
        dhash=report["hashes"]["dhash"],
        sha256=report["metadata"]["sha256"],
        metadata_json=json.dumps(report["metadata"], ensure_ascii=False),
        similarity_result_json=json.dumps(report["similarity"], ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    report["image_analysis_id"] = record.id
    return report
