"""Public configuration: feature flags and the tier catalogue.

Clients render "Coming soon" vs live features from this response, so
launching a feature is a server-side flag flip, never an app release.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...accounts.tiers import tier_catalogue
from ...config import Settings
from ..deps import settings_dep

router = APIRouter(tags=["config"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/config")
def public_config(settings: Settings = Depends(settings_dep)) -> dict:
    return {
        "app_name": settings.app_name,
        "flags": {
            "paid_subscriptions": settings.flag_paid_subscriptions,
            "performance_fee": settings.flag_performance_fee,
            "crypto_trading": settings.flag_crypto_trading,
            "bank_linking": settings.flag_bank_linking,
            "live_trading": settings.flag_live_trading,
            "google_auth": settings.google_auth_configured,
            "trading_kill_switch": settings.trading_kill_switch,
            "open_beta": settings.flag_open_beta,
        },
        "providers": {
            "payments": settings.payment_provider,
            "banking": settings.banking_provider,
            "llm": settings.llm_provider,
        },
        "tiers": tier_catalogue(settings.flag_open_beta),
        "default_performance_fee_pct": settings.default_performance_fee_pct,
    }
