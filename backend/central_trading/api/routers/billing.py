from __future__ import annotations

import html
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...accounts.service import AccountService
from ...billing.providers import MockPayments, PaymentError, PaymentProvider
from ...config import Settings
from ..deps import current_user, db_session, payments_dep, settings_dep
from ..schemas import AuthOut, CheckoutCompleteIn, TierChangeIn, UserOut

router = APIRouter(prefix="/billing", tags=["billing"])


@router.post("/change-tier", response_model=AuthOut)
def change_tier(body: TierChangeIn, user: User = Depends(current_user), db: Session = Depends(db_session),
                settings: Settings = Depends(settings_dep), payments: PaymentProvider = Depends(payments_dep)) -> AuthOut:
    result = AccountService(db, settings, payments).change_tier(user, body.tier, body.client)
    return AuthOut(status=result["status"], user=UserOut.of(result["user"]) if "user" in result else None,
                   checkout_url=result.get("checkout_url"))


@router.post("/checkout/complete", response_model=AuthOut)
def complete_checkout(body: CheckoutCompleteIn, db: Session = Depends(db_session), settings: Settings = Depends(settings_dep),
                      payments: PaymentProvider = Depends(payments_dep)) -> AuthOut:
    result = AccountService(db, settings, payments).finalize_checkout(body.session_id)
    return AuthOut(status="active", token=result["token"], user=UserOut.of(result["user"]))


@router.get("/return")
def checkout_return(client: str = "web", session_id: str | None = None, cancelled: int = 0,
                    settings: Settings = Depends(settings_dep)) -> RedirectResponse:
    """Hosted checkout redirects here; we bounce to the right client surface."""
    if client == "ios":
        query = "cancelled=1" if cancelled or not session_id else f"session_id={quote(session_id)}"
        return RedirectResponse(f"{settings.ios_url_scheme}://checkout?{query}")
    if cancelled or not session_id:
        return RedirectResponse(f"{settings.web_base_url}/signup?cancelled=1")
    return RedirectResponse(f"{settings.web_base_url}/checkout/complete?session_id={quote(session_id)}")


@router.post("/webhook")
async def stripe_webhook(request: Request, db: Session = Depends(db_session), settings: Settings = Depends(settings_dep),
                         payments: PaymentProvider = Depends(payments_dep)) -> dict:
    try:
        session_id = payments.parse_webhook(await request.body(), request.headers.get("stripe-signature"))
    except PaymentError as exc:
        raise HTTPException(400, str(exc)) from exc
    if session_id:
        AccountService(db, settings, payments).finalize_checkout(session_id)
    return {"received": True}


# --- Mock hosted checkout page (stands in for Stripe until keys exist) -------
_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Central Trading - Test checkout</title><style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#0a0a0b;color:#f4f4f5;font:16px/1.5 system-ui,sans-serif}}
.card{{width:min(420px,calc(100vw - 32px));background:#141416;border:1px solid #2a2a2e;border-radius:16px;padding:28px}}
h1{{font-size:20px;margin:0 0 4px}}.muted{{color:#a1a1aa;font-size:14px}}.price{{font-size:36px;font-weight:700;margin:20px 0}}
.badge{{display:inline-block;background:#3f0d12;color:#ff4d5e;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600}}
button{{width:100%;padding:14px;border:0;border-radius:10px;font-size:16px;font-weight:600;cursor:pointer;margin-top:12px}}
.pay{{background:#e11d2e;color:#fff}}.pay:hover{{background:#c81424}}.cancel{{background:transparent;color:#a1a1aa;border:1px solid #2a2a2e}}
</style></head><body><form class="card" method="post">
<span class="badge">TEST MODE</span><h1>Central Trading {tier}</h1><div class="muted">{email}</div>
<div class="price">${amount}<span class="muted"> / month</span></div>
<div class="muted">No real card is charged. Set PAYMENT_PROVIDER=stripe to use Stripe Checkout.</div>
<button class="pay" name="action" value="pay">Pay ${amount}</button>
<button class="cancel" name="action" value="cancel">Cancel</button></form></body></html>"""


@router.get("/mock/checkout/{session_id}", response_class=HTMLResponse, include_in_schema=False)
def mock_checkout_page(session_id: str) -> HTMLResponse:
    row = MockPayments.session(session_id)
    if row is None:
        raise HTTPException(404, "Unknown checkout session")
    return HTMLResponse(_PAGE.format(tier=html.escape(row.tier.title()), email=html.escape(row.email), amount=f"{row.amount:.2f}"))


@router.post("/mock/checkout/{session_id}", include_in_schema=False)
async def mock_checkout_submit(session_id: str, request: Request) -> RedirectResponse:
    form = await request.form()
    row = MockPayments.session(session_id)
    if row is None:
        raise HTTPException(404, "Unknown checkout session")
    if form.get("action") != "pay":
        return RedirectResponse(row.cancel_url, status_code=303)
    return RedirectResponse(MockPayments.mark_paid(session_id), status_code=303)
