"""Payment providers: a hosted-checkout abstraction.

Both providers expose the same three-step contract the account flows rely on:

1. ``create_checkout`` returns a URL. The client opens it (browser tab on
   web, ASWebAuthenticationSession on iOS).
2. After paying, the provider redirects to our ``success_url``. The client
   then calls ``POST /api/billing/checkout/complete``.
3. ``get_checkout`` verifies the payment server-side (never trust the
   redirect alone) and returns the metadata we attached.

* ``mock``   - a self-hosted test checkout page served by this API. The whole
               signup -> pay -> account flow works before any Stripe account exists.
* ``stripe`` - Stripe Checkout in subscription mode. Needs STRIPE_SECRET_KEY,
               STRIPE_WEBHOOK_SECRET, STRIPE_PRICE_PRO and STRIPE_PRICE_ELITE.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import JSON, Boolean, DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ..accounts.models import new_id
from ..config import Settings, get_settings
from ..db import Base, session_scope
from ..providers import ProviderNotConfiguredError, ProviderRegistry

SESSION_PLACEHOLDER = "{CHECKOUT_SESSION_ID}"  # Stripe's success_url template variable


@dataclass(frozen=True)
class CheckoutSession:
    id: str
    url: str


@dataclass(frozen=True)
class CheckoutStatus:
    paid: bool
    metadata: dict = field(default_factory=dict)
    customer_id: str | None = None
    subscription_id: str | None = None


class PaymentError(RuntimeError):
    pass


class PaymentProvider(ABC):
    name = "base"

    @abstractmethod
    def create_checkout(self, *, tier: str, price_usd: float, email: str, success_url: str, cancel_url: str,
                        metadata: dict, customer_id: str | None = None) -> CheckoutSession: ...

    @abstractmethod
    def get_checkout(self, session_id: str) -> CheckoutStatus: ...

    @abstractmethod
    def cancel_subscription(self, subscription_id: str) -> None: ...

    def parse_webhook(self, payload: bytes, signature: str | None) -> str | None:
        """Return the id of a completed checkout session, or None to ignore the event."""
        return None


payment_registry: ProviderRegistry[PaymentProvider] = ProviderRegistry("payments")


class MockCheckoutRow(Base):
    __tablename__ = "mock_checkout_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    tier: Mapped[str] = mapped_column(String(16))
    email: Mapped[str] = mapped_column(String(320))
    amount: Mapped[float] = mapped_column(Float)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    paid: Mapped[bool] = mapped_column(Boolean, default=False)
    success_url: Mapped[str] = mapped_column(Text)
    cancel_url: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


@payment_registry.register("mock")
class MockPayments(PaymentProvider):
    name = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def create_checkout(self, *, tier, price_usd, email, success_url, cancel_url, metadata, customer_id=None):
        with session_scope() as s:
            row = MockCheckoutRow(tier=tier, email=email, amount=price_usd, meta=metadata,
                                  success_url=success_url, cancel_url=cancel_url)
            s.add(row)
            s.flush()
            session_id = row.id
        return CheckoutSession(session_id, f"{self.settings.public_api_url}/api/billing/mock/checkout/{session_id}")

    def get_checkout(self, session_id):
        with session_scope() as s:
            row = s.get(MockCheckoutRow, session_id)
            if row is None:
                raise PaymentError("unknown checkout session")
            return CheckoutStatus(row.paid, dict(row.meta or {}), f"mock_cus_{row.email}", f"mock_sub_{row.id}" if row.paid else None)

    def cancel_subscription(self, subscription_id):
        return None

    # -- the mock "hosted page" calls these --
    @staticmethod
    def session(session_id: str) -> MockCheckoutRow | None:
        with session_scope() as s:
            return s.get(MockCheckoutRow, session_id)

    @staticmethod
    def mark_paid(session_id: str) -> str:
        with session_scope() as s:
            row = s.get(MockCheckoutRow, session_id)
            if row is None:
                raise PaymentError("unknown checkout session")
            row.paid = True
            return row.success_url.replace(SESSION_PLACEHOLDER, row.id)


@payment_registry.register("stripe")
class StripePayments(PaymentProvider):
    name = "stripe"

    def __init__(self, settings: Settings) -> None:
        if not settings.stripe_secret_key:
            raise ProviderNotConfiguredError("Set STRIPE_SECRET_KEY (and price ids) in .env")
        import stripe

        stripe.api_key = settings.stripe_secret_key
        self._stripe = stripe
        self._webhook_secret = settings.stripe_webhook_secret
        self._prices = {"pro": settings.stripe_price_pro, "elite": settings.stripe_price_elite}

    def create_checkout(self, *, tier, price_usd, email, success_url, cancel_url, metadata, customer_id=None):
        price = self._prices.get(tier)
        if not price:
            raise ProviderNotConfiguredError(f"Set STRIPE_PRICE_{tier.upper()} in .env")
        params = {
            "mode": "subscription",
            "line_items": [{"price": price, "quantity": 1}],
            "success_url": success_url,
            "cancel_url": cancel_url,
            "metadata": {k: str(v) for k, v in metadata.items()},
            "subscription_data": {"metadata": {k: str(v) for k, v in metadata.items()}},
        }
        params["customer" if customer_id else "customer_email"] = customer_id or email
        session = self._stripe.checkout.Session.create(**params)
        return CheckoutSession(session.id, session.url)

    def get_checkout(self, session_id):
        s = self._stripe.checkout.Session.retrieve(session_id)
        paid = s.status == "complete" and s.payment_status in ("paid", "no_payment_required")
        return CheckoutStatus(paid, dict(s.metadata or {}), s.customer, s.subscription)

    def cancel_subscription(self, subscription_id):
        self._stripe.Subscription.cancel(subscription_id)

    def parse_webhook(self, payload, signature):
        if not self._webhook_secret:
            raise ProviderNotConfiguredError("Set STRIPE_WEBHOOK_SECRET to receive webhooks")
        try:
            event = self._stripe.Webhook.construct_event(payload, signature or "", self._webhook_secret)
        except Exception as exc:  # signature or payload problem: reject
            raise PaymentError(f"invalid webhook: {exc}") from exc
        if event["type"] == "checkout.session.completed":
            return event["data"]["object"]["id"]
        return None


@lru_cache
def get_payments() -> PaymentProvider:
    settings = get_settings()
    return payment_registry.create(settings.payment_provider, settings)

