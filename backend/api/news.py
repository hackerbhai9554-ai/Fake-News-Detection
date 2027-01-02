"""
TruthLens AI — Phase 5: News Analysis, History, Dashboard & Model Metrics APIs
==============================================================================
Endpoints:
  POST /api/analyze
  POST /api/analyze-url
  GET  /api/history
  GET  /api/history/{analysis_id}
  GET  /api/dashboard
  GET  /api/model-performance
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.api.auth import get_current_user, get_optional_user
from backend.database.db import get_db
from backend.database.models import Evidence, ImageAnalysis, ModelPerformance, NewsAnalysis, User
from backend.fact_check.evidence_ranker import run_fact_check_pipeline
from backend.ml.explain import explain_prediction
from backend.ml.multilingual_predict import predict_multilingual
from backend.security_utils import SSRFBlockedError, fetch_article_from_url

router = APIRouter(prefix="/api", tags=["News Analysis & Analytics"])


class AnalyzeTextRequest(BaseModel):
    headline: Optional[str] = Field(default="", max_length=400)
    text: str = Field(..., min_length=10, max_length=12000)
    language: str = Field(default="auto", pattern="^(auto|en|hi)$")
    domain: str = Field(default="liar2", pattern="^(liar2|fakenewsnet)$")
    include_explanation: bool = Field(default=True)
    include_fact_check: bool = Field(default=True)


class AnalyzeUrlRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    language: str = Field(default="auto", pattern="^(auto|en|hi)$")
    domain: str = Field(default="fakenewsnet", pattern="^(liar2|fakenewsnet)$")
    include_explanation: bool = Field(default=True)
    include_fact_check: bool = Field(default=True)


def run_full_analysis_core(
    combined_text: str,
    preferred_language: str,
    english_domain: str,
    include_explanation: bool,
    include_fact_check: bool,
    db: Session,
    user: Optional[User],
    input_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Shared orchestration logic used by `/api/analyze`, `/api/analyze-url`, and extension."""
    ml_result = predict_multilingual(
        combined_text,
        preferred_language=preferred_language,
        english_domain=english_domain,
    )
    if "error" in ml_result:
        raise HTTPException(status_code=400, detail=ml_result["error"])

    # Run Explainable AI (LIME + SHAP) for English calibrated linear models
    explanation = None
    routed_lang = ml_result.get("routed_language", "en")
    if include_explanation and routed_lang == "en":
        try:
            exp_full = explain_prediction(
                combined_text[:1500],
                dataset=english_domain,
                method="both",
                num_features=8,
                lime_samples=250,
            )
            explanation = exp_full.get("explanation")
        except Exception:
            explanation = None
    elif include_explanation and routed_lang == "hi":
        explanation = {
            "summary": (
                "Hindi predictions currently use our hybrid word+character TF-IDF model. "
                "Local LIME/SHAP token attribution is active for English models; pair Hindi "
                "results with verified external fact-checks below."
            ),
            "lime": None,
            "shap": None,
            "highlights": [],
            "epistemic_note": "ML prediction reflects statistical text patterns, NOT proof of misinformation.",
        }

    # Independent fact-checking engine (never invents evidence!)
    fact_check = None
    evidence_category = "Not checked"
    if include_fact_check:
        lang_hint = "hi" if routed_lang == "hi" else ("en" if routed_lang == "en" else None)
        fact_check = run_fact_check_pipeline(combined_text, language_code=lang_hint, max_claims=2)
        evidence_category = fact_check.get("evidence_category", "Insufficient evidence")

    # Save to database ONLY when user is authenticated (private per-user history!)
    saved_id = None
    if user is not None:
        record = NewsAnalysis(
            user_id=user.id,
            input_text=combined_text[:8000],
            input_url=input_url,
            language=ml_result.get("detected_language", {}).get("language", "en"),
            domain=ml_result.get("dataset_domain", english_domain),
            prediction=ml_result["prediction"],
            is_uncertain=bool(ml_result.get("is_uncertain", False)),
            confidence=float(ml_result["confidence"]),
            prob_fake=float(ml_result["probabilities"]["class_1_fake_or_misleading"]),
            model_name=ml_result["model_name"],
            model_version=ml_result.get("model_version", "v1"),
            evidence_category=evidence_category,
            explanation_json=json.dumps(explanation, ensure_ascii=False) if explanation else None,
        )
        db.add(record)
        db.flush()  # populate record.id before inserting Evidence FK rows

        if fact_check and fact_check.get("evidence"):
            for ev in fact_check["evidence"]:
                db.add(Evidence(
                    analysis_id=record.id,
                    source_name=ev.get("source_name", "Unknown")[:140],
                    source_url=ev.get("source_url", "")[:2048],
                    source_verdict=ev.get("source_verdict", "")[:140],
                    publication_date=ev.get("publication_date", "")[:60],
                    relevance_score=float(ev.get("relevance_score", 0.0)),
                    matched_claim=ev.get("matched_claim", "")[:1000],
                ))
        db.commit()
        saved_id = record.id

    return {
        "analysis_id": saved_id,
        "saved_to_history": saved_id is not None,
        "input_url": input_url,
        **ml_result,
        "explanation": explanation,
        "fact_check": fact_check,
    }


@router.post("/analyze")
def analyze_news(
    body: AnalyzeTextRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    headline = (body.headline or "").strip()
    combined = f"{headline}\n\n{body.text.strip()}".strip() if headline else body.text.strip()
    return run_full_analysis_core(
        combined_text=combined,
        preferred_language=body.language,
        english_domain=body.domain,
        include_explanation=body.include_explanation,
        include_fact_check=body.include_fact_check,
        db=db,
        user=user,
    )


@router.post("/analyze-url")
def analyze_url(
    body: AnalyzeUrlRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    try:
        article = fetch_article_from_url(body.url)
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch article from URL: {exc}")

    if len(article["text"]) < 20:
        raise HTTPException(status_code=422, detail="Could not extract enough readable article text from that URL.")

    res = run_full_analysis_core(
        combined_text=article["text"],
        preferred_language=body.language,
        english_domain=body.domain,
        include_explanation=body.include_explanation,
        include_fact_check=body.include_fact_check,
        db=db,
        user=user,
        input_url=article["final_url"],
    )
    res["article_meta"] = {
        "title": article["title"],
        "domain": article["domain"],
        "paragraph_count": article["paragraph_count"],
        "char_count": article["char_count"],
    }
    return res


@router.get("/history")
def list_history(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Strictly returns ONLY the authenticated user's own history (IDOR defense)."""
    rows = (
        db.query(NewsAnalysis)
        .filter(NewsAnalysis.user_id == current_user.id)
        .order_by(NewsAnalysis.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "input_text_preview": r.input_text[:200],
                "input_url": r.input_url,
                "language": r.language,
                "domain": r.domain,
                "prediction": r.prediction,
                "is_uncertain": r.is_uncertain,
                "confidence": round(r.confidence, 4),
                "model_name": r.model_name,
                "evidence_category": r.evidence_category,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/history/{analysis_id}")
def get_history_detail(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch a single report strictly owned by the authenticated user (404 otherwise)."""
    row = (
        db.query(NewsAnalysis)
        .filter(NewsAnalysis.id == analysis_id, NewsAnalysis.user_id == current_user.id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis report not found.")

    evidence = [
        {
            "id": e.id,
            "source_name": e.source_name,
            "source_url": e.source_url,
            "source_verdict": e.source_verdict,
            "publication_date": e.publication_date,
            "relevance_score": e.relevance_score,
            "matched_claim": e.matched_claim,
        }
        for e in row.evidence_items
    ]
    return {
        "id": row.id,
        "input_text": row.input_text,
        "input_url": row.input_url,
        "language": row.language,
        "domain": row.domain,
        "prediction": row.prediction,
        "is_uncertain": row.is_uncertain,
        "confidence": round(row.confidence, 4),
        "prob_fake": round(row.prob_fake, 4),
        "model_name": row.model_name,
        "model_version": row.model_version,
        "evidence_category": row.evidence_category,
        "explanation": json.loads(row.explanation_json) if row.explanation_json else None,
        "evidence": evidence,
        "created_at": row.created_at.isoformat(),
    }


@router.get("/dashboard")
def get_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Aggregated analytics strictly scoped to the authenticated user."""
    rows = (
        db.query(NewsAnalysis)
        .filter(NewsAnalysis.user_id == current_user.id)
        .order_by(NewsAnalysis.created_at.desc())
        .all()
    )
    img_count = db.query(ImageAnalysis).filter(ImageAnalysis.user_id == current_user.id).count()

    total = len(rows)
    misleading = sum(
        1 for r in rows
        if (not r.is_uncertain) and any(k in r.prediction.lower() for k in ("fake", "misleading", "false"))
    )
    uncertain = sum(1 for r in rows if r.is_uncertain)
    other = total - misleading - uncertain

    lang_counts = dict(Counter(r.language for r in rows))
    trend_counts = dict(sorted(Counter(r.created_at.strftime("%Y-%m-%d") for r in rows).items()))
    domain_counts = dict(Counter(r.domain for r in rows))

    recent = [
        {
            "id": r.id,
            "preview": r.input_text[:120],
            "language": r.language,
            "prediction": r.prediction,
            "confidence": round(r.confidence, 4),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows[:8]
    ]

    return {
        "user": {"id": current_user.id, "full_name": current_user.full_name, "email": current_user.email},
        "totals": {
            "total_analyzed": total,
            "misleading_predictions": misleading,
            "other_predictions": other,
            "uncertain_predictions": uncertain,
            "images_verified": img_count,
        },
        "prediction_distribution": {
            "Misleading / Fake Pattern": misleading,
            "Other / Reliable Pattern": other,
            "Uncertain — Needs Verification": uncertain,
        },
        "language_distribution": lang_counts,
        "domain_distribution": domain_counts,
        "daily_trend": trend_counts,
        "recent_history": recent,
    }


@router.get("/model-performance")
def get_model_performance(db: Session = Depends(get_db)):
    """Returns REAL measured Phase 1–3 model metrics seeded in the database."""
    rows = db.query(ModelPerformance).order_by(ModelPerformance.dataset, ModelPerformance.f1_score.desc()).all()
    grouped: Dict[str, List[dict]] = {}
    for r in rows:
        grouped.setdefault(r.dataset, []).append({
            "model_name": r.model_name,
            "accuracy": r.accuracy,
            "precision": r.precision,
            "recall": r.recall,
            "f1_score": r.f1_score,
            "roc_auc": r.roc_auc,
            "brier_score": r.brier_score,
            "evaluation_date": r.evaluation_date.isoformat(),
        })
    return {
        "source": "Measured held-out test evaluations (Phases 1–3). No fabricated metrics.",
        "datasets": grouped,
    }
