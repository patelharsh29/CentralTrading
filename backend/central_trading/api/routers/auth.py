from __future__ import annotations

from urllib.parse import quote

import httpx
import jwt
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from ...accounts import google
from ...accounts.models import User
from ...accounts.service import AccountService
from ...billing.providers import PaymentProvider
from ...config import Settings
from ..deps import current_user, db_session, payments_dep, settings_dep
from ..schemas import AuthOut, LoginIn, ProfileIn, SignupIn, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


def _auth_out(result: dict) -> AuthOut:
    user = result.get("user")
    return AuthOut(
        status=result.get("status", "active"), token=result.get("token"),
        user=UserOut.of(user) if user is not None else None, checkout_url=result.get("checkout_url"),
    )


@router.post("/signup", response_model=AuthOut, status_code=201)
def signup(body: SignupIn, db: Session = Depends(db_session), settings: Settings = Depends(settings_dep),
           payments: PaymentProvider = Depends(payments_dep)) -> AuthOut:
    result = AccountService(db, settings, payments).signup(
        email=body.email, password=body.password, display_name=body.display_name, tier=body.tier, client=body.client
    )
    return _auth_out(result)


@router.post("/login", response_model=AuthOut)
def login(body: LoginIn, db: Session = Depends(db_session), settings: Settings = Depends(settings_dep),
          payments: PaymentProvider = Depends(payments_dep)) -> AuthOut:
    return _auth_out(AccountService(db, settings, payments).login(body.email, body.password))


@router.get("/google/start")
def google_start(tier: str = Query("free", pattern="^(free|pro|elite)$"), client: str = Query("web", pattern="^(web|ios)$"),
                 settings: Settings = Depends(settings_dep)) -> RedirectResponse:
    return RedirectResponse(google.authorization_url(settings, tier, client))


@router.get("/google/callback")
def google_callback(code: str, state: str, db: Session = Depends(db_session), settings: Settings = Depends(settings_dep),
                    payments: PaymentProvider = Depends(payments_dep)) -> RedirectResponse:
    try:
        st = google.parse_state(state)
        claims = google.exchange_code(settings, code)
    except (jwt.InvalidTokenError, httpx.HTTPError, KeyError) as exc:
        raise HTTPException(400, f"Google sign-in failed: {exc}") from exc
    result = AccountService(db, settings, payments).google_login_or_signup(
        email=claims["email"], google_sub=claims["sub"], name=claims.get("name", ""), tier=st["tier"], client=st["client"]
    )
    if result.get("status") == "payment_required":
        return RedirectResponse(result["checkout_url"])
    token = quote(result["token"])
    if st["client"] == "ios":
        return RedirectResponse(f"{settings.ios_url_scheme}://auth?token={token}")
    return RedirectResponse(f"{settings.web_base_url}/auth/callback#token={token}")


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> UserOut:
    return UserOut.of(user)


@router.patch("/me", response_model=UserOut)
def update_me(body: ProfileIn, user: User = Depends(current_user)) -> UserOut:
    user.display_name = body.display_name.strip()
    return UserOut.of(user)
