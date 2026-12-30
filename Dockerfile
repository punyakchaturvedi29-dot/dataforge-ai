# Public recruiter demo: the V6 source archive is extracted and built, not the older V5 tree.
FROM python:3.12-slim AS source
COPY DataForge-AI-v6-demo.zip /release.zip
RUN python -m zipfile -e /release.zip /release

FROM node:24-slim AS web
WORKDIR /web
COPY --from=source /release/frontend/ ./
ENV VITE_PUBLIC_DEMO=true
RUN npm ci --no-audit --no-fund && npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATAFORGE_DATA_DIR=/data FRONTEND_DIST=/app/frontend/dist \
    PUBLIC_DEMO=true LLM_ENABLED=false MAX_UPLOAD_MB=1 MAX_ROWS=5000 MAX_COLUMNS=50 MAX_CELLS=250000 \
    MAX_JSON_BODY_KB=128 WORKSPACE_TTL_DAYS=0.083 MAX_CACHED_WORKSPACES=2 TRAINING_MAX_ROWS=1000 \
    TRAINING_TIME_BUDGET_S=20 MAX_CONCURRENT_JOBS=1 MAX_QUEUED_JOBS=2 ML_N_JOBS=1 BATCH_PREDICT_MAX_ROWS=1000 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    CORS_ORIGINS=https://dataforge-ai-omega.vercel.app
WORKDIR /app/backend
COPY --from=source /release/backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=source /release/backend/ ./
COPY --from=source /release/sample_data.csv /app/sample_data.csv
COPY --from=web /web/dist /app/frontend/dist
RUN useradd --create-home --uid 10001 dataforge && mkdir -p /data && chown dataforge /data
USER dataforge
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
