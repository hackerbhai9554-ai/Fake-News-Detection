"""
TruthLens AI — Phase 5: FastAPI Application Entrypoint
======================================================

Features:
  - Auto-initializes SQLAlchemy tables & seeds real Phase 1–3 ML metrics on startup
  - Strict CORS configuration via `.env`
  - Security response headers (`nosniff`, `DENY`, `Referrer-Policy`)
  - Sliding-window per-client rate limiter (`429 Too Many Requests`)
  - Full REST API under `/api/*` + Swagger docs at `/docs`
  - Serves the frontend SPA/pages cleanly from `frontend/` (Phase 6!)
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import auth, extension, factcheck, image, news
from backend.config import PROJECT_ROOT
from backend.database.db import SessionLocal, init_db
from backend.database.seed import seed_model_performance
from backend.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("truthlens.main")

settings = get_settings()

# Lightweight sliding-window rate limiter (per client IP per minute)
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as db:
        seeded = seed_model_performance(db)
        logger.info("Database ready. Seeded/verified %d real model_performance rows.", seeded)
    yield


app = FastAPI(
    title="TruthLens AI API",
    description=(
        "AI-Powered Fake News Detection & Verification Platform combining calibrated ML, "
        "Explainable AI (LIME & SHAP), Hindi-English detection, external fact-checking, "
        "and perceptual-hash image verification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Strict CORS (supports configured local origins + chrome-extension origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=r"^chrome-extension://[a-z]{32}$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    # Rate-limit /api/* requests (skip health check & static files)
    if request.url.path.startswith("/api/") and request.url.path != "/api/health":
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_per_minute:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please wait a minute before retrying."},
            )
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# Register API Routers
app.include_router(auth.router)
app.include_router(news.router)
app.include_router(factcheck.router)
app.include_router(image.router)
app.include_router(extension.router)


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "service": "TruthLens AI",
        "version": "1.0.0",
        "environment": settings.app_env,
    }


# Serve frontend assets when Phase 6 files exist
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists() and (FRONTEND_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
