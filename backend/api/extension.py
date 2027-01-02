"""
TruthLens AI — Phase 5: Chrome Extension Endpoint (for Phase 7 MV3 Extension)
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.api.auth import get_optional_user
from backend.api.news import run_full_analysis_core
from backend.database.db import get_db
from backend.database.models import User

router = APIRouter(prefix="/api/extension", tags=["Chrome Extension"])


class ExtensionAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=8000)
    page_url: Optional[str] = Field(default=None, max_length=2048)
    title: Optional[str] = Field(default="", max_length=400)
    language: str = Field(default="auto", pattern="^(auto|en|hi)$")


@router.post("/analyze")
def extension_analyze(
    body: ExtensionAnalyzeRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    combined = f"{body.title.strip()}\n\n{body.text.strip()}".strip() if body.title else body.text.strip()
    return run_full_analysis_core(
        combined_text=combined,
        preferred_language=body.language,
        english_domain="fakenewsnet",
        include_explanation=True,
        include_fact_check=True,
        db=db,
        user=user,
        input_url=body.page_url,
    )
