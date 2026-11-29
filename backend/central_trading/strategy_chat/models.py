"""Chat attached to a running strategy, and the changes it proposes.

The assistant never edits a strategy directly: it *proposes* a change (a
new program or new settings, plus a readable diff), and nothing changes
until the user applies it.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ..accounts.models import new_id, utcnow
from ..db import Base


class StrategyChatMessage(Base):
    __tablename__ = "strategy_chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    target_type: Mapped[str] = mapped_column(String(16))  # practice | auto
    target_id: Mapped[str] = mapped_column(String(36), index=True)
    role: Mapped[str] = mapped_column(String(16))  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    proposal_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class StrategyProposal(Base):
    __tablename__ = "strategy_proposals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    target_type: Mapped[str] = mapped_column(String(16))
    target_id: Mapped[str] = mapped_column(String(36), index=True)
    summary: Mapped[str] = mapped_column(Text)
    changes: Mapped[list] = mapped_column(JSON)  # human-readable diff lines
    payload: Mapped[dict] = mapped_column(JSON)  # {"program": {...}} or {"settings": {...}}
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending | applied | dismissed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
