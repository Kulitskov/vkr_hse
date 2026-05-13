# syntax=docker/dockerfile:1.6
#
# News-aggregator service image.
#
# Build (CPU):
#     docker build -t news-aggregator:cpu .
# Build (GPU): same Dockerfile — install the CUDA-enabled torch wheel by
# setting `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121`.
#     docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 \
#                  -t news-aggregator:gpu .
#
# Run:
#     docker run -p 8000:8000 \
#       -v $(pwd)/models_weights:/app/models_weights \
#       news-aggregator:cpu
#
# Weights are NOT baked into the image. Mount your local `models_weights/`
# directory at /app/models_weights so the service finds the trained
# artefacts (embedder, fasttext, RuBERT/DistilBERT, LR heads).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    WEIGHTS_DIR=/app/models_weights \
    HF_HOME=/app/.cache/huggingface

# Build-time deps required to compile fasttext + numpy/scipy wheels on slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential g++ gcc \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python deps ------------------------------------------------------------
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install --upgrade pip \
 && pip install --extra-index-url "${TORCH_INDEX}" -r requirements.txt

# --- Code -------------------------------------------------------------------
COPY app/         ./app/
COPY pipelines/   ./pipelines/
COPY models/      ./models/
COPY frontend/    ./frontend/
COPY data/        ./data/
COPY examples/    ./examples/
COPY tests/       ./tests/
COPY scripts/     ./scripts/
COPY pyproject.toml Makefile ./

# Empty placeholder; the entrypoint fills it on first start unless a volume
# is mounted with pre-fetched weights.
RUN mkdir -p /app/models_weights /app/.cache/huggingface \
 && chmod +x scripts/entrypoint.sh

EXPOSE 8000

# Healthcheck — /api/health reports which modes are usable with the current
# weights. The probe just checks that the server is reachable.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/health > /dev/null || exit 1

# Entrypoint: download missing HF weights, then run uvicorn.
ENTRYPOINT ["scripts/entrypoint.sh"]
