"""Broker resolution: which account does this user trade in?

1. The user's own connected broker (their API keys, encrypted at rest).
2. For the master user only: the platform's ALPACA_* keys from .env
   (the owner trading their own account).
3. Otherwise the built-in paper broker, which works with no setup at all.
"""

from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.security import decrypt_secret
from ..config import Settings
from ..ingestion.service import IngestionService
from .alpaca import AlpacaBroker
from .base import Account, BrokerError, BrokerProvider, OrderRequest, OrderResult, Position
from .paper import PaperBroker


def _price_fn(settings: Settings):
    ingestion = IngestionService(settings)
    return ingestion.market_data.get_latest_price


def broker_for_user(db: Session, user: User, settings: Settings) -> BrokerProvider:
    from ..trading.models import BrokerConnection

    conn = db.scalar(select(BrokerConnection).where(BrokerConnection.user_id == user.id)
                     .order_by(BrokerConnection.created_at.desc()))
    if conn is not None and conn.provider == "alpaca":
        creds = json.loads(decrypt_secret(conn.credentials))
        return AlpacaBroker(creds["api_key"], creds["api_secret"], paper=conn.is_paper)
    if user.is_master and settings.alpaca_configured and settings.broker_provider == "alpaca":
        return AlpacaBroker(settings.alpaca_api_key, settings.alpaca_api_secret,
                            paper="paper" in settings.alpaca_trading_url, base_url=settings.alpaca_trading_url)
    return PaperBroker(db, user.id, _price_fn(settings))


__all__ = ["Account", "AlpacaBroker", "BrokerError", "BrokerProvider", "OrderRequest", "OrderResult",
           "PaperBroker", "Position", "broker_for_user"]
