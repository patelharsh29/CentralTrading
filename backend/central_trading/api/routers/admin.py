"""Master-user administration: users, VIP fee overrides, kill switches."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...config import Settings
from ..deps import db_session, master_user, settings_dep
from ..schemas import FeeOverrideIn, UserOut

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(master_user)])


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(db_session)) -> list[UserOut]:
    return [UserOut.of(u) for u in db.scalars(select(User).order_by(User.created_at.desc()))]


@router.put("/users/{user_id}/fee", response_model=UserOut)
def set_fee_override(user_id: str, body: FeeOverrideIn, db: Session = Depends(db_session),
                     settings: Settings = Depends(settings_dep)) -> UserOut:
    """Make a user VIP with a custom rate, or clear it with fee_pct=null."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    if body.fee_pct is not None and body.fee_pct > settings.default_performance_fee_pct:
        raise HTTPException(400, f"VIP rate can't exceed the default {settings.default_performance_fee_pct}%")
    user.fee_override_pct = body.fee_pct
    return UserOut.of(user)


@router.put("/users/{user_id}/halt", response_model=UserOut)
def set_trading_halt(user_id: str, halted: bool, db: Session = Depends(db_session)) -> UserOut:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    user.trading_halted = halted
    return UserOut.of(user)
