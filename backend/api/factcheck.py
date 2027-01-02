"""
TruthLens AI — Phase 5: Fact-Check REST Endpoint
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.fact_check.evidence_ranker import run_fact_check_pipeline

router = APIRouter(prefix="/api", tags=["Fact-Checking"])


class FactCheckRequest(BaseModel):
    text: str = Field(..., min_length=8, max_length=6000)
    language: Optional[str] = Field(default=None, pattern="^(en|hi)$")
    max_claims: int = Field(default=2, ge=1, le=5)


@router.post("/fact-check")
def fact_check_endpoint(body: FactCheckRequest):
    return run_fact_check_pipeline(
        text=body.text,
        language_code=body.language,
        max_claims=body.max_claims,
    )
