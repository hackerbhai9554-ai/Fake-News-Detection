"""
TruthLens AI — Phase 5: Centralized Environment Settings
========================================================
Reads configuration safely from `.env` (never exposing secrets in code/frontend).
"""

from __future__ import annotations

import logging
import os
import secrets
from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("truthlens.settings")

_EPHEMERAL_DEV_SECRET = secrets.token_hex(32)


class Settings(BaseSettings):
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    cors_allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500,http://127.0.0.1:5500"

    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    database_url: str = "sqlite:///./truthlens.db"
    google_fact_check_api_key: str = ""
    rate_limit_per_minute: int = 60

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def effective_jwt_secret(self) -> str:
        val = (self.jwt_secret_key or "").strip()
        if not val or val.startswith("replace-with-"):
            if self.app_env.lower() == "production":
                raise RuntimeError("JWT_SECRET_KEY must be set to a strong secret in production!")
            logger.warning("JWT_SECRET_KEY not configured in .env; using ephemeral dev secret for this process.")
            return _EPHEMERAL_DEV_SECRET
        return val

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    # Bridge GOOGLE_FACT_CHECK_API_KEY into os.environ for backend/fact_check/search.py
    if s.google_fact_check_api_key and not os.environ.get("GOOGLE_FACT_CHECK_API_KEY"):
        os.environ["GOOGLE_FACT_CHECK_API_KEY"] = s.google_fact_check_api_key
    return s
