# Central Trading as ONE container, for a free Hugging Face Space (Docker SDK).
#
# Why one container: a free Space runs a single image and exposes one port
# (7860). nginx serves the built web app on that port and proxies /api to
# the API on 127.0.0.1:8000; the background worker and the backup loop run
# alongside (see entrypoint.sh). The database is SQLite, restored from and
# backed up to a private HF dataset (central_trading.ops.backup), because
# free Spaces have no persistent disk.
#
# Build context: the repository root.  docker build -f infra/huggingface/Dockerfile .

# --- 1. C++ backtesting engine ---------------------------------------------
FROM debian:bookworm-slim AS engine
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make && rm -rf /var/lib/apt/lists/*
WORKDIR /src/engine
COPY engine/ .
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j "$(nproc)" && ./build/ct_tests

# --- 2. Web app ----------------------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ .
RUN npm run build

# --- 3. Runtime ----------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ENGINE_BINARY=/app/bin/ct_engine CT_DATA_DIR=/app/data MODEL_DIR=/app/data/models \
    DATABASE_URL=sqlite:////app/data/central_trading.db \
    ENVIRONMENT=production ALLOW_SQLITE_IN_PRODUCTION=true EVENT_BUS=memory \
    FLAG_OPEN_BETA=true FLAG_PAID_SUBSCRIPTIONS=false FLAG_BANK_LINKING=false FLAG_LIVE_TRADING=false \
    MODEL_REFRESH_IN_API=false LLM_DAILY_CALL_LIMIT=300 \
    PAYMENT_PROVIDER=mock BANKING_PROVIDER=mock BROKER_PROVIDER=paper CRYPTO_BROKER_PROVIDER=paper \
    API_THREADS=40
# libgomp1: OpenMP for LightGBM/XGBoost. nginx: serves the SPA and proxies the API.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 nginx-light && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user
WORKDIR /app
COPY backend/pyproject.toml backend/
COPY backend/central_trading backend/central_trading
RUN pip install ./backend "huggingface_hub>=0.25"
COPY --from=engine /src/engine/build/ct_engine /app/bin/ct_engine
COPY --from=web /web/dist /app/web
COPY infra/huggingface/nginx.conf /app/nginx.conf
COPY infra/huggingface/entrypoint.sh /app/entrypoint.sh
# Spaces run the container as uid 1000: everything it writes lives under /app/data or /tmp.
RUN mkdir -p /app/data && chown -R user /app/data && chmod +x /app/entrypoint.sh
USER user
EXPOSE 7860
CMD ["/app/entrypoint.sh"]
