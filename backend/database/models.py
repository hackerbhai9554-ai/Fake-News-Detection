"""
TruthLens AI — Phase 5: Relational Database Schema (SQLAlchemy 2.0 ORM)
=======================================================================

Tables:
  - `users`             : registered accounts (Argon2 password hashes only!)
  - `revoked_tokens`    : server-side JWT revocation list for real logout
  - `news_analysis`     : per-user analysis reports (prediction, language, XAI, evidence summary)
  - `evidence`          : external fact-check articles linked via FK to `news_analysis`
  - `image_analysis`    : uploaded image hashes (pHash/dHash/SHA-256), EXIF & similarity results
  - `model_performance` : REAL measured evaluation metrics seeded from Phase 1–3 reports
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    analyses: Mapped[list["NewsAnalysis"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    image_checks: Mapped[list["ImageAnalysis"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    jti: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class NewsAnalysis(Base):
    __tablename__ = "news_analysis"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    input_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    language: Mapped[str] = mapped_column(String(32), default="en", nullable=False)
    domain: Mapped[str] = mapped_column(String(64), default="liar2", nullable=False)
    prediction: Mapped[str] = mapped_column(String(120), nullable=False)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    prob_fake: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(140), nullable=False)
    model_version: Mapped[str] = mapped_column(String(120), default="v1", nullable=False)
    evidence_category: Mapped[str] = mapped_column(String(80), default="Insufficient evidence", nullable=False)
    explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True, nullable=False)

    user: Mapped[User | None] = relationship(back_populates="analyses")
    evidence_items: Mapped[list["Evidence"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    image_items: Mapped[list["ImageAnalysis"]] = relationship(back_populates="analysis")


class Evidence(Base):
    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("news_analysis.id", ondelete="CASCADE"), index=True, nullable=False)
    source_name: Mapped[str] = mapped_column(String(140), nullable=False)
    source_url: Mapped[str] = mapped_column(String(2048), default="", nullable=False)
    source_verdict: Mapped[str] = mapped_column(String(140), nullable=False)
    publication_date: Mapped[str] = mapped_column(String(60), default="", nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    matched_claim: Mapped[str] = mapped_column(Text, default="", nullable=False)

    analysis: Mapped[NewsAnalysis] = relationship(back_populates="evidence_items")


class ImageAnalysis(Base):
    __tablename__ = "image_analysis"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int | None] = mapped_column(ForeignKey("news_analysis.id", ondelete="SET NULL"), nullable=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=True)
    filename: Mapped[str] = mapped_column(String(160), default="upload", nullable=False)
    image_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)  # pHash
    dhash: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    similarity_result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    analysis: Mapped[NewsAnalysis | None] = relationship(back_populates="image_items")
    user: Mapped[User | None] = relationship(back_populates="image_checks")


class ModelPerformance(Base):
    __tablename__ = "model_performance"
    __table_args__ = (UniqueConstraint("dataset", "model_name", name="uq_dataset_model"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    evaluation_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
