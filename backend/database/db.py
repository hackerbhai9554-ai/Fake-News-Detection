"""
TruthLens AI — Phase 5: SQLAlchemy Engine & Session Management
==============================================================
Supports SQLite locally and PostgreSQL in production via `DATABASE_URL`.
"""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.settings import get_settings


class Base(DeclarativeBase):
    pass


def _build_engine(db_url: str):
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    return create_engine(db_url, connect_args=connect_args, future=True)


settings = get_settings()
engine = _build_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db():
    """FastAPI dependency yielding a scoped DB session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables if they do not exist yet."""
    from backend.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
