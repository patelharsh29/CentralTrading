"""FastAPI dependencies: DB session, current user, role checks."""

from __future__ import annotations

import jwt
from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.security import decode_token
from ..billing.providers import PaymentProvider, get_payments
from ..config import Settings, get_settings
from ..db import get_session


def db_session(session: Session = Depends(get_session)) -> Session:
    return session


def current_user(authorization: str | None = Header(default=None), db: Session = Depends(db_session)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = decode_token(authorization.split(" ", 1)[1])
    except jwt.InvalidTokenError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired - please sign in again") from None
    user = db.get(User, payload["sub"])
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Account no longer exists")
    return user


def master_user(user: User = Depends(current_user)) -> User:
    if not user.is_master:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Master account only")
    return user


def settings_dep() -> Settings:
    return get_settings()


def payments_dep() -> PaymentProvider:
    return get_payments()
