# TruthLens AI — Production Container Image (Python + FastAPI + ML)
# Compatible with Local Docker (8000), Render ($PORT), Railway ($PORT), & HF Spaces (7860)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/app/.nltk_data \
    PORT=8000

# Minimal runtime deps for OpenCV headless & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for container security
RUN useradd --create-home --shell /bin/bash truthlens
WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && pip install -r backend/requirements.txt \
    && python -c "import nltk; [nltk.download(p, download_dir='/app/.nltk_data', quiet=True) for p in ('stopwords','wordnet','omw-1.4')]"

COPY backend ./backend
COPY frontend ./frontend
COPY reports ./reports

# Ensure writable app & DB directory for non-root user
RUN chown -R truthlens:truthlens /app
USER truthlens

EXPOSE 8000 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f "http://127.0.0.1:${PORT}/api/health" || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
