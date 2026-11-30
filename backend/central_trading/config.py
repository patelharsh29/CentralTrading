"""Typed application settings, loaded from environment variables / ``.env``.

Why one settings object: every provider choice (``*_PROVIDER``), credential,
model name and feature flag is declared here with a safe default, so the
whole system's configuration surface is reviewable in one file and the
``.env.example`` at the repo root can be generated from it by eye.

Secrets that must exist but that a developer shouldn't have to invent
(JWT signing key, credential-encryption key) are generated once and kept in
``.data/secrets.json`` during development. Production must set them
explicitly; ``Settings.validate_for_production`` enforces that.
"""

from __future__ import annotations

import json
import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
# Local state (dev SQLite DB, dev-only secrets, saved models). Containers set
# CT_DATA_DIR to a writable volume: the installed package directory is read-only.
DATA_DIR = Path(os.environ.get("CT_DATA_DIR") or REPO_ROOT / ".data")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"),),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App ------------------------------------------------------------
    environment: Literal["development", "test", "production"] = "development"
    app_name: str = "Central Trading"
    public_api_url: str = "http://localhost:8000"
    web_base_url: str = "http://localhost:5173"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    # Deep-link scheme the iOS app registers; OAuth and checkout redirect here.
    ios_url_scheme: str = "centraltrading"

    # --- Storage / streaming ---------------------------------------------
    # SQLite keeps local dev dependency-free; docker-compose points this at
    # Postgres + TimescaleDB, which is what production runs.
    database_url: str = f"sqlite:///{DATA_DIR / 'central_trading.db'}"
    redis_url: str | None = None
    event_bus: Literal["memory", "redis", "kafka"] = "memory"
    kafka_bootstrap_servers: str | None = None

    # --- Provider selection (the swappable seams) ---------------------------
    market_data_provider: str = "alpaca"  # alpaca | synthetic
    news_provider: str = "alpha_vantage,alpaca"  # comma list = merged feeds
    broker_provider: str = "alpaca"  # alpaca | paper
    crypto_broker_provider: str = "alpaca"  # alpaca | coinbase
    llm_provider: str = "anthropic"  # anthropic | openai_compatible | mock
    payment_provider: str = "mock"  # mock | stripe
    banking_provider: str = "mock"  # mock | plaid
    sentiment_scorer: str = "hybrid"  # hybrid | lexicon | provider | llm | finbert
    # SEC EDGAR asks every automated client to identify itself with a contact
    # email in the User-Agent (https://www.sec.gov/os/accessing-edgar-data).
    # Set it in .env; it is sent only to sec.gov and never logged.
    sec_contact_email: str = ""
    # Global cap on paid LLM calls per UTC day (0 = no cap). A public beta sets it
    # so sign-ups can't run up the API bill; per-user chat limits apply as well.
    llm_daily_call_limit: int = 0
    # A single-container deployment (e.g. a free Hugging Face Space) runs on
    # SQLite with periodic backups (``ops.backup``) instead of Postgres. Only
    # for small paper-trading betas: SQLite has one writer at a time.
    allow_sqlite_in_production: bool = False

    # --- Alpaca (market data, news, stock + crypto execution) ---------------
    alpaca_api_key: str | None = None
    alpaca_api_secret: str | None = None
    alpaca_base_url: str = "https://paper-api.alpaca.markets"
    alpaca_data_url: str = "https://data.alpaca.markets"
    alpaca_data_feed: str = "sip"  # sip (all exchanges, 15-min delayed on free plan) | iex

    # --- News ---------------------------------------------------------------
    alpha_vantage_api_key: str | None = None

    # --- LLM ------------------------------------------------------------------
    anthropic_api_key: str | None = None
    # Each tier maps to a model + effort. Upgrading a tier to a bigger model
    # is an env change (e.g. LLM_MODEL_ELITE=claude-fable-5-2).
    llm_model_free: str = "claude-opus-5-5"
    llm_model_pro: str = "claude-opus-5-5"
    llm_model_elite: str = "claude-opus-5-5"
    llm_effort_free: str = "low"
    llm_effort_pro: str = "medium"
    llm_effort_elite: str = "high"
    # Model for internal structured tasks (strategy parsing, news scoring).
    llm_model_utility: str = "claude-opus-5-5"
    llm_effort_utility: str = "low"
    # Any OpenAI-compatible server (OpenAI, vLLM, Ollama, Together, ...).
    openai_compatible_base_url: str | None = None
    openai_compatible_api_key: str | None = None

    # --- Payments (Stripe) ----------------------------------------------------
    stripe_secret_key: str | None = None
    stripe_webhook_secret: str | None = None
    stripe_price_pro: str | None = None
    stripe_price_elite: str | None = None

    # --- Banking (Plaid) ------------------------------------------------------
    plaid_client_id: str | None = None
    plaid_secret: str | None = None
    plaid_env: Literal["sandbox", "development", "production"] = "sandbox"

    # --- Crypto (Coinbase Advanced Trade, optional alternative to Alpaca) ----
    coinbase_api_key: str | None = None
    coinbase_api_secret: str | None = None

    # --- Auth -----------------------------------------------------------------
    jwt_secret: str | None = None
    jwt_ttl_minutes: int = 60 * 24 * 7
    credential_encryption_key: str | None = None  # Fernet key for broker/bank creds
    google_client_id: str | None = None
    google_client_secret: str | None = None
    # The platform owner. Signing up / in with this email grants master rights
    # (VIP fee overrides, user admin). Never hardcode it in code.
    master_user_email: str | None = None

    # --- Engine ---------------------------------------------------------------
    engine_binary: str = str(REPO_ROOT / "engine" / "build" / "ct_engine")
    model_dir: str = str(DATA_DIR / "models")

    # --- Feature flags (server-side, read by web + iOS at runtime) -----------
    flag_paid_subscriptions: bool = True
    # Open beta: free signups get every paper-trading feature (the "beta" plan).
    flag_open_beta: bool = False
    flag_performance_fee: bool = False  # legal gate: needs securities counsel first
    flag_crypto_trading: bool = True
    flag_bank_linking: bool = True
    flag_live_trading: bool = False  # real-money orders; paper trading is always on
    trading_kill_switch: bool = False  # global: blocks every new order instantly

    # --- Prediction skill gate ---------------------------------------------------
    # ML predictions only drive trades once their out-of-sample record shows
    # skill: AUC at least this high over at least this many resolved calls.
    # Set PREDICTION_MIN_AUC=0 to let predictions trade regardless (not advised).
    prediction_min_auc: float = 0.52
    prediction_min_calls: int = 200

    # --- Trading v2: auto-traders, market scanning, sizing ----------------------
    # Position sizing uses a volatility *forecast*: "har" = HAR-RV model
    # (Corsi 2009), "ewma" = RiskMetrics exponentially weighted vol.
    vol_model: Literal["har", "ewma"] = "har"
    stock_model_universe: int = 500  # most liquid US stocks the AI ranks and trades
    crypto_model_universe: int = 30  # most liquid crypto pairs
    model_history_years: int = 6
    practice_check_minutes: int = 5  # how often active practice strategies are evaluated
    # Where models are (re)built. False (production): only the worker builds them,
    # so an API process never spends minutes of CPU on training. True: the API
    # also starts a background build when a run is missing or stale (handy when
    # running the API alone in development, and in tests).
    model_refresh_in_api: bool = False
    # Concurrency budget of one API process. FastAPI runs every sync endpoint and
    # sync dependency on a thread pool of ``api_threads``; a request can hold a
    # pooled DB connection *between* those hops (``current_user`` loads the user,
    # then the endpoint runs on another thread). If threads > connections, all
    # threads can end up waiting for a connection while every connection waits
    # for a thread: a deadlock that load-testing 200 users found. So the pool
    # (db_pool_size + db_max_overflow) is kept >= api_threads; ``init_runtime``
    # enforces it. Postgres only (SQLite uses one connection per thread).
    api_threads: int = 40
    db_pool_size: int = 20
    db_max_overflow: int = 30
    db_pool_timeout: float = 10.0  # fail a request in 10 s rather than hang for 30

    # --- Business rules ---------------------------------------------------------
    default_performance_fee_pct: float = Field(5.0, ge=0, le=100)

    # ---------------------------------------------------------------------
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def alpaca_trading_url(self) -> str:
        # Accept both ".../v2" and the bare host so either .env style works.
        return self.alpaca_base_url.rstrip("/").removesuffix("/v2")

    @property
    def alpaca_configured(self) -> bool:
        return bool(self.alpaca_api_key and self.alpaca_api_secret)

    @property
    def google_auth_configured(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    def effective_secret(self, name: Literal["jwt_secret", "credential_encryption_key"]) -> str:
        """Return a configured secret, or a dev-only one persisted on disk."""
        value = getattr(self, name)
        if value:
            return value
        if self.environment == "production":
            raise RuntimeError(f"{name.upper()} must be set in production")
        return _dev_secrets()[name]

    def validate_for_production(self) -> None:
        if self.environment != "production":
            return
        missing = [n for n in ("jwt_secret", "credential_encryption_key") if not getattr(self, n)]
        if self.is_sqlite and not self.allow_sqlite_in_production:
            missing.append("database_url (Postgres)")
        if missing:
            raise RuntimeError("Production config incomplete: " + ", ".join(missing))


def _dev_secrets() -> dict[str, str]:
    from cryptography.fernet import Fernet

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "secrets.json"
    if path.exists():
        return json.loads(path.read_text())
    values = {
        "jwt_secret": secrets.token_urlsafe(48),
        "credential_encryption_key": Fernet.generate_key().decode(),
    }
    path.write_text(json.dumps(values))
    path.chmod(0o600)
    return values


@lru_cache
def get_settings() -> Settings:
    return Settings()
