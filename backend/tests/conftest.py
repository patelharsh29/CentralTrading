"""Test configuration: an isolated SQLite DB and offline providers.

Environment variables take priority over the repo's ``.env``, so tests
never touch real Alpaca/Anthropic/Stripe accounts or the dev database.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="ct-tests-"))

os.environ.update({
    "ENVIRONMENT": "test",
    "DATABASE_URL": f"sqlite:///{_TMP / 'test.db'}",
    "MARKET_DATA_PROVIDER": "synthetic",
    "NEWS_PROVIDER": "synthetic",
    "LLM_PROVIDER": "mock",
    "EVENT_BUS": "memory",
    "PAYMENT_PROVIDER": "mock",
    "BANKING_PROVIDER": "mock",
    "BROKER_PROVIDER": "paper",
    "CRYPTO_BROKER_PROVIDER": "paper",
    "SENTIMENT_SCORER": "hybrid",
    "MASTER_USER_EMAIL": "owner@example.com",
    "ALPACA_API_KEY": "",
    "ALPACA_API_SECRET": "",
    "ANTHROPIC_API_KEY": "",
    "GOOGLE_CLIENT_ID": "",
    "GOOGLE_CLIENT_SECRET": "",
    "JWT_SECRET": "test-secret-not-for-production-use-0123456789",
    "MODEL_DIR": str(_TMP / "models"),
})


@pytest.fixture(scope="session", autouse=True)
def _database():
    from central_trading.config import get_settings
    from central_trading.db import init_db

    get_settings.cache_clear()
    init_db()
    yield
