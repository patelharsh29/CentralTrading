"""Account flows: signup with tier selection, login, Google, tier changes.

Paid-signup sequence (identical on web and iOS):

    POST /auth/signup {tier: "pro", ...}
      -> PendingSignup stored (password already hashed), checkout created
      <- {status: "payment_required", checkout_url}
    user pays on the hosted page -> redirected to /api/billing/return
      -> redirected to the client (web route or iOS deep link) with session_id
    POST /billing/checkout/complete {session_id}
      -> provider confirms payment -> User created on the paid tier
      <- {token, user}

The Stripe webhook runs the same idempotent ``finalize_checkout``, so the
account is created even if the user closes the tab right after paying.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..billing.providers import SESSION_PLACEHOLDER, PaymentProvider
from ..config import Settings
from .models import PendingSignup, User, new_id
from .security import create_token, hash_password, verify_password
from .tiers import get_tier, signup_tier

Client = Literal["web", "ios"]
TOKEN_ISSUE_WINDOW = timedelta(hours=2)  # how long a paid checkout can be redeemed for a login token


class AccountError(ValueError):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def normalize_email(email: str) -> str:
    return email.strip().lower()


def find_user_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(func.lower(User.email) == normalize_email(email)))


def _is_master(email: str, settings: Settings) -> bool:
    return bool(settings.master_user_email) and normalize_email(email) == normalize_email(settings.master_user_email)


def _create_user(db: Session, settings: Settings, *, email: str, display_name: str, tier: str,
                 password_hash: str | None = None, google_sub: str | None = None,
                 customer_id: str | None = None, subscription_id: str | None = None) -> User:
    user = User(
        email=normalize_email(email), display_name=display_name.strip() or email.split("@")[0],
        tier=tier, password_hash=password_hash, google_sub=google_sub,
        is_master=_is_master(email, settings), payment_customer_id=customer_id, subscription_id=subscription_id,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        # Two signups for the same email at once: both pass the existence check,
        # the unique index rejects the second. Report it like the check would.
        db.rollback()
        raise AccountError("An account with this email already exists", 409) from None
    return user


def return_url(settings: Settings, client: Client) -> str:
    return f"{settings.public_api_url}/api/billing/return?client={client}&session_id={SESSION_PLACEHOLDER}"


def cancel_url(settings: Settings, client: Client) -> str:
    if client == "ios":
        return f"{settings.public_api_url}/api/billing/return?client=ios&cancelled=1"
    return f"{settings.web_base_url}/signup?cancelled=1"


class AccountService:
    def __init__(self, db: Session, settings: Settings, payments: PaymentProvider) -> None:
        self.db, self.settings, self.payments = db, settings, payments

    # -- signup / login ----------------------------------------------------
    def signup(self, *, email: str, password: str | None, display_name: str, tier: str,
               client: Client = "web", google_sub: str | None = None) -> dict:
        tier = signup_tier(tier, self.settings)
        plan = get_tier(tier)
        if find_user_by_email(self.db, email):
            raise AccountError("An account with this email already exists", 409)
        if password is not None and len(password) < 8:
            raise AccountError("Password must be at least 8 characters")
        password_hash = hash_password(password) if password else None

        if not plan.is_paid:
            user = _create_user(self.db, self.settings, email=email, display_name=display_name, tier=tier,
                                password_hash=password_hash, google_sub=google_sub)
            return {"status": "active", "token": create_token(user.id), "user": user}

        if not self.settings.flag_paid_subscriptions:
            raise AccountError("Paid plans are coming soon - start on Free and upgrade later", 403)
        # Create the checkout before writing anything: if the payment provider
        # fails, no orphan pending signup is left behind.
        pending = PendingSignup(id=new_id(), email=normalize_email(email), password_hash=password_hash,
                                google_sub=google_sub, display_name=display_name, tier=tier)
        checkout = self.payments.create_checkout(
            tier=tier, price_usd=plan.price_usd, email=pending.email,
            success_url=return_url(self.settings, client), cancel_url=cancel_url(self.settings, client),
            metadata={"kind": "signup", "pending_id": pending.id, "tier": tier},
        )
        pending.checkout_session_id = checkout.id
        self.db.add(pending)
        return {"status": "payment_required", "checkout_url": checkout.url, "pending_signup_id": pending.id}

    def login(self, email: str, password: str) -> dict:
        user = find_user_by_email(self.db, email)
        if user is None or not verify_password(password, user.password_hash):
            raise AccountError("Incorrect email or password", 401)
        user.tier = signup_tier(user.tier, self.settings)  # Free users join the open beta
        return {"token": create_token(user.id), "user": user}

    def google_login_or_signup(self, *, email: str, google_sub: str, name: str, tier: str, client: Client) -> dict:
        user = self.db.scalar(select(User).where(User.google_sub == google_sub)) or find_user_by_email(self.db, email)
        if user is not None:
            if user.google_sub is None:
                user.google_sub = google_sub  # link Google to an existing email account
            user.tier = signup_tier(user.tier, self.settings)
            return {"status": "active", "token": create_token(user.id), "user": user}
        return self.signup(email=email, password=None, display_name=name, tier=tier, client=client, google_sub=google_sub)

    # -- tiers -------------------------------------------------------------
    def change_tier(self, user: User, tier: str, client: Client = "web") -> dict:
        plan = get_tier(tier)
        if tier == user.tier:
            return {"status": "updated", "user": user}
        if not plan.is_paid:
            if user.subscription_id:
                self.payments.cancel_subscription(user.subscription_id)
            user.tier, user.subscription_id = tier, None
            return {"status": "updated", "user": user}
        if not self.settings.flag_paid_subscriptions:
            raise AccountError("Paid plans are coming soon", 403)
        checkout = self.payments.create_checkout(
            tier=tier, price_usd=plan.price_usd, email=user.email,
            success_url=return_url(self.settings, client), cancel_url=cancel_url(self.settings, client),
            metadata={"kind": "tier_change", "user_id": user.id, "tier": tier},
            customer_id=user.payment_customer_id if self.payments.name == "stripe" else None,
        )
        return {"status": "payment_required", "checkout_url": checkout.url}

    # -- checkout completion (redirect + webhook both land here) -----------
    def finalize_checkout(self, session_id: str) -> dict:
        status = self.payments.get_checkout(session_id)
        if not status.paid:
            raise AccountError("Payment has not completed", 402)
        meta = status.metadata
        if meta.get("kind") == "signup":
            pending = self.db.get(PendingSignup, meta.get("pending_id"))
            if pending is None or pending.checkout_session_id != session_id:
                raise AccountError("Unknown signup", 404)
            if pending.status == "completed":
                user = self.db.get(User, pending.user_id)
            else:
                user = find_user_by_email(self.db, pending.email) or _create_user(
                    self.db, self.settings, email=pending.email, display_name=pending.display_name,
                    tier=pending.tier, password_hash=pending.password_hash, google_sub=pending.google_sub,
                    customer_id=status.customer_id, subscription_id=status.subscription_id,
                )
                pending.status, pending.user_id = "completed", user.id
            created = pending.created_at.replace(tzinfo=pending.created_at.tzinfo or timezone.utc)
            fresh = datetime.now(timezone.utc) - created < TOKEN_ISSUE_WINDOW
            return {"user": user, "token": create_token(user.id) if fresh else None}
        if meta.get("kind") == "tier_change":
            user = self.db.get(User, meta.get("user_id"))
            if user is None:
                raise AccountError("Unknown user", 404)
            if user.subscription_id and user.subscription_id != status.subscription_id:
                self.payments.cancel_subscription(user.subscription_id)  # replace, don't double-bill
            user.tier = meta.get("tier", user.tier)
            user.subscription_id = status.subscription_id
            user.payment_customer_id = status.customer_id or user.payment_customer_id
            return {"user": user, "token": None}
        raise AccountError("Unrecognised checkout", 400)
