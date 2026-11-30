"""Database engine, sessions, and schema bootstrap.

SQLAlchemy 2.0 ORM with one declarative ``Base`` shared by every domain
module (ingestion, accounts, trading, ...). Each domain keeps its tables in
its own ``models.py``; ``init_db`` imports them all so ``create_all`` sees
the full schema.

On Postgres with the TimescaleDB extension, the market-bar table is turned
into a hypertable: bars are append-mostly and always queried by
(symbol, time range), which is exactly what Timescale's time partitioning
and chunk pruning are built for. On SQLite (local dev / tests) the same
table is just a regular table with a composite primary key.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    url = settings.database_url
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    kwargs: dict = {"pool_pre_ping": True, "pool_size": settings.db_pool_size,
                    "max_overflow": settings.db_max_overflow, "pool_timeout": settings.db_pool_timeout}
    if settings.is_sqlite:
        db_path = url.removeprefix("sqlite:///")
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # timeout: wait up to 30 s for the single SQLite writer instead of failing
        # at once when a background job (model refresh, worker) is writing.
        kwargs = {"connect_args": {"check_same_thread": False, "timeout": 30}}
    engine = create_engine(url, **kwargs)
    if settings.is_sqlite:

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return engine


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Unit-of-work: commit on success, roll back on any exception."""
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency version of ``session_scope``."""
    with session_scope() as session:
        yield session


# Domains that own tables. Imported for their side effect of registering
# tables on Base.metadata; a domain that doesn't exist yet is skipped.
_MODEL_MODULES = ("ingestion.models", "accounts.models", "billing.providers", "chat.models", "trading.models",
                  "universe.models", "autotrader.models", "practice.models", "strategy_chat.models")


def import_all_models() -> None:
    for module in _MODEL_MODULES:
        try:
            importlib.import_module(f"{__package__}.{module}")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith(f"{__package__}.{module.split('.')[0]}"):
                continue
            raise


def init_db() -> None:
    import_all_models()
    engine = get_engine()
    Base.metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        _enable_timescale(engine)


def _enable_timescale(engine: Engine) -> None:
    with engine.begin() as conn:
        has_ext = conn.execute(
            text("SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'")
        ).first()
        if not has_ext:
            return
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
        conn.execute(
            text(
                "SELECT create_hypertable('market_bars', 'ts', "
                "if_not_exists => TRUE, migrate_data => TRUE)"
            )
        )
