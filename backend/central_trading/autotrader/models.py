"""Auto-trader tables: one AI-managed portfolio per user per asset class,
plus a cache of model runs (training on hundreds of symbols takes minutes,
so results are computed once and reused)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from ..accounts.models import new_id, utcnow
from ..db import Base


class AutoTrader(Base):
    __tablename__ = "auto_traders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    asset_class: Mapped[str] = mapped_column(String(16))  # stocks | crypto
    status: Mapped[str] = mapped_column(String(16), default="active")  # active | paused | stopped
    settings: Mapped[dict] = mapped_column(JSON)  # AutoTraderSettings
    # Which positions this trader owns ({symbol: qty}), so it never sells
    # holdings that belong to the user or to another strategy.
    holdings: Mapped[dict] = mapped_column(JSON, default=dict)
    started_value: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_rebalanced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    asset_class: Mapped[str] = mapped_column(String(16), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # picks | backtest
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
