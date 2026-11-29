"""Request/response schemas shared by the web and iOS clients."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from ..accounts.fees import effective_fee_pct
from ..accounts.models import User
from ..config import get_settings


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str
    tier: str
    is_master: bool
    is_vip: bool
    fee_pct: float
    has_password: bool
    google_linked: bool
    trading_halted: bool
    created_at: datetime

    @classmethod
    def of(cls, u: User) -> "UserOut":
        return cls(
            id=u.id, email=u.email, display_name=u.display_name, tier=u.tier, is_master=u.is_master,
            is_vip=u.fee_override_pct is not None, fee_pct=effective_fee_pct(u, get_settings()),
            has_password=u.password_hash is not None, google_linked=u.google_sub is not None,
            trading_halted=u.trading_halted, created_at=u.created_at,
        )


class SignupIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(default="", max_length=120)
    tier: Literal["free", "pro", "elite"] = "free"
    client: Literal["web", "ios"] = "web"


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class AuthOut(BaseModel):
    status: Literal["active", "updated", "payment_required"] = "active"
    token: str | None = None
    user: UserOut | None = None
    checkout_url: str | None = None


class ProfileIn(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)


class TierChangeIn(BaseModel):
    tier: Literal["free", "pro", "elite"]
    client: Literal["web", "ios"] = "web"


class CheckoutCompleteIn(BaseModel):
    session_id: str


class FeeOverrideIn(BaseModel):
    # None clears the override (back to the default rate).
    fee_pct: float | None = Field(default=None, ge=0, le=100)


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    detail: str
