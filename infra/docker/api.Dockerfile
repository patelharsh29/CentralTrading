# Backend image: API, workers, and the C++ engine binary in one image.
# Build from the repo root:  docker build -f infra/docker/api.Dockerfile -t central-trading-api .

# --- Stage 1: compile the engine (no third-party deps, so this stays small) ---
FROM debian:bookworm-slim AS engine
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make && rm -rf /var/lib/apt/lists/*
WORKDIR /src/engine
COPY engine/ .
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j "$(nproc)" && ./build/ct_tests

# --- Stage 2: Python runtime ---
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ENGINE_BINARY=/app/bin/ct_engine MODEL_DIR=/app/data/models CT_DATA_DIR=/app/data
# libgomp1: OpenMP runtime that LightGBM and XGBoost link against (not in -slim).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY backend/pyproject.toml backend/
COPY backend/central_trading backend/central_trading
RUN pip install ./backend
COPY --from=engine /src/engine/build/ct_engine /app/bin/ct_engine
RUN mkdir -p /app/data && chown -R app /app/data
USER app
EXPOSE 8000
# Override CMD for workers: python -m central_trading.worker / central_trading.sentiment worker
CMD ["uvicorn", "central_trading.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
