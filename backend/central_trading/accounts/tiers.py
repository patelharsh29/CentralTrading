"""Subscription tiers: the single source of truth for plans and limits.

Web and iOS fetch this catalogue from ``GET /api/config``, so pricing or
limits change on the server without shipping a new app build.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..config import Settings


@dataclass(frozen=True)
class Tier:
    id: str
    name: str
    price_usd: float
    tagline: str
    chat_messages_per_day: int | None  # None = unlimited
    max_strategies: int | None
    ml_signals: bool
    live_trading: bool  # real-money orders (still gated by the global flag)
    features: list[str] = field(default_factory=list)

    @property
    def is_paid(self) -> bool:
        return self.price_usd > 0


TIERS: dict[str, Tier] = {
    "free": Tier(
        "free", "Free", 0.0, "Chat, research, and one paper-trading strategy",
        chat_messages_per_day=30, max_strategies=1, ml_signals=False, live_trading=False,
        features=["AI chat for coding, writing and markets", "1 strategy", "Paper trading", "News sentiment"],
    ),
    "pro": Tier(
        "pro", "Pro", 19.99, "Serious research with ML signals",
        chat_messages_per_day=300, max_strategies=5, ml_signals=True, live_trading=False,
        features=["Everything in Free", "300 messages/day", "5 strategies", "ML signal models", "Deeper reasoning"],
    ),
    "elite": Tier(
        "elite", "Elite", 49.99, "Unlimited strategies and live trading",
        chat_messages_per_day=None, max_strategies=None, ml_signals=True, live_trading=True,
        features=["Everything in Pro", "Unlimited chat", "Unlimited strategies", "Live trading (when enabled)",
                  "Maximum reasoning depth"],
    ),
}


def get_tier(tier_id: str) -> Tier:
    try:
        return TIERS[tier_id]
    except KeyError:
        raise ValueError(f"unknown tier '{tier_id}'") from None


def model_for(tier_id: str, settings: Settings) -> tuple[str, str]:
    """(model, effort) for a tier's chat. Configured via LLM_MODEL_* / LLM_EFFORT_*."""
    return {
        "free": (settings.llm_model_free, settings.llm_effort_free),
        "pro": (settings.llm_model_pro, settings.llm_effort_pro),
        "elite": (settings.llm_model_elite, settings.llm_effort_elite),
    }[tier_id]


def tier_catalogue() -> list[dict]:
    return [{**asdict(t), "is_paid": t.is_paid} for t in TIERS.values()]
