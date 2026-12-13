# PitLane prediction provider — the frozen plan-3 model behind POST /predict.
#
# Build context is the repository root (see render.yaml / serve/README.md):
#   docker build -f serve/Dockerfile -t pitlane-predictor .
#   docker run --rm -p 8100:8100 -e PREDICTOR_API_TOKEN=secret pitlane-predictor
#
# The data snapshot travels in the image (serve/data/, 4.4 MB) because data/ is git-ignored and laps.parquet cannot be
# re-ingested reproducibly (results/plan4/FREEZE_RECONCILIATION_REPORT.md).
FROM python:3.13-slim

# libgomp1 is lightgbm's OpenMP runtime; the rest of the stack is wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src:/app \
    HOST=0.0.0.0 \
    PORT=8100

WORKDIR /app

COPY serve/requirements.txt /app/serve/requirements.txt
RUN pip install --no-cache-dir -r /app/serve/requirements.txt

# Code: the reusable library plus the serving layer. Nothing from results/, notebooks/ or experiments/ is needed.
COPY src/pitlane /app/src/pitlane
COPY serve/__init__.py serve/contract.py serve/predictor.py serve/api.py /app/serve/

# The freeze record and the frozen config, verified against each other at boot (a mismatch refuses to start).
COPY methodologies/P3_final/frozen_config.yaml methodologies/P3_final/FREEZE.md /app/methodologies/P3_final/

# The serving snapshot, laid out exactly where `pitlane.config` expects it, so the code path is identical to predict.py.
COPY serve/data/processed/entries2.parquet serve/data/processed/latent_strengths.parquet /app/data/processed/
COPY serve/data/interim/plan3/laps.parquet serve/data/interim/plan3/pits.parquet /app/data/interim/plan3/
COPY serve/data/external/ /app/data/external/

RUN useradd --create-home --uid 10001 pitlane
USER pitlane

EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8100'), timeout=4)"]

CMD ["python", "-m", "serve.api"]
