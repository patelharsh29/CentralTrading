"""Practice strategies: the user's own instructions, executed exactly."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ..accounts.models import new_id, utcnow
from ..db import Base


class PracticeStrategy(Base):
    __tablename__ = "practice_strategies"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    asset_class: Mapped[str] = mapped_column(String(16))  # stocks | crypto
    name: Mapped[str] = mapped_column(String(120))
    instructions: Mapped[str] = mapped_column(Text)
    program: Mapped[dict] = mapped_column(JSON)  # practice.program.Program
    status: Mapped[str] = mapped_column(String(16), default="draft")  # draft | active | paused | finished
    # Live state per leg symbol: {"AAPL": {"status": "waiting|holding|sold", "qty", "entry_price",
    # "entry_date", "high_since_entry", "exit_price", "exit_date", "exit_reason"}}
    state: Mapped[dict] = mapped_column(JSON, default=dict)
    backtest: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
