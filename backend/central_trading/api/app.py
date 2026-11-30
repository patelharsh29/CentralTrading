"""FastAPI application factory.

Every route lives under ``/api``. Domain errors are translated into HTTP
responses with readable messages in one place, so routers stay focused on
the happy path.
"""

from __future__ import annotations

import importlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..accounts.service import AccountError
from ..billing.providers import PaymentError
from ..config import get_settings
from ..db import init_db
from ..providers import ProviderNotConfiguredError, ProviderNotFoundError

log = logging.getLogger(__name__)

# Routers in build order; ones not present on an earlier branch are skipped.
_ROUTERS = ("config", "auth", "billing", "admin", "chat", "trading", "brokers", "banking",
            "markets", "auto", "practice", "strategy_chat", "portfolio", "options")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.validate_for_production()
    init_runtime(settings)
    init_db()
    yield


def init_runtime(settings) -> None:
    """Size the sync-endpoint thread pool and check it against the DB pool (see Settings.api_threads)."""
    import anyio.to_thread

    if not settings.is_sqlite and settings.db_pool_size + settings.db_max_overflow < settings.api_threads:
        raise RuntimeError(
            f"DB pool ({settings.db_pool_size}+{settings.db_max_overflow}) is smaller than API_THREADS "
            f"({settings.api_threads}): under load every thread could wait on a connection held by a request "
            "that is itself waiting for a thread. Raise DB_POOL_SIZE/DB_MAX_OVERFLOW or lower API_THREADS.")
    anyio.to_thread.current_default_thread_limiter().total_tokens = settings.api_threads


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=f"{settings.app_name} API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
    for name in _ROUTERS:
        try:
            module = importlib.import_module(f"{__package__}.routers.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"{__package__}.routers.{name}":
                continue
            raise
        app.include_router(module.router, prefix="/api")

    def _error(status: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": message})

    @app.exception_handler(AccountError)
    async def _account_error(_: Request, exc: AccountError):
        return _error(exc.status, str(exc))

    @app.exception_handler(ProviderNotConfiguredError)
    async def _not_configured(_: Request, exc: ProviderNotConfiguredError):
        return _error(503, f"Not configured yet: {exc}")

    @app.exception_handler(ProviderNotFoundError)
    async def _not_found(_: Request, exc: ProviderNotFoundError):
        return _error(500, str(exc))

    @app.exception_handler(PaymentError)
    async def _payment_error(_: Request, exc: PaymentError):
        return _error(402, str(exc))

    @app.exception_handler(ValueError)
    async def _value_error(_: Request, exc: ValueError):
        return _error(400, str(exc))

    return app


app = create_app()
