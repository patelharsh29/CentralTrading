"""Bank linking for deposits and withdrawals (non-custodial).

Money moves between the user's bank and *their brokerage account*. It never
passes through an account we control. With Plaid that means:

    Link (user picks bank) -> public_token -> access_token
    -> processor token for the broker -> the broker's ACH transfer API

* ``mock``  - instant fake bank ("Test Bank ****0000"). Transfers adjust the
              built-in paper account, so the full UX works in development.
* ``plaid`` - real Plaid Link and token exchange (sandbox/development/
              production by PLAID_ENV). Real transfers also need the broker
              side (Alpaca Broker API ACH, or Plaid Transfer approval), which
              is account-level onboarding, not code.
"""

from __future__ import annotations

import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache

import httpx

from ..config import Settings, get_settings
from ..providers import ProviderNotConfiguredError, ProviderRegistry


@dataclass(frozen=True)
class LinkedAccount:
    access_token: str
    institution: str
    mask: str


class BankingProvider(ABC):
    name = "base"

    @abstractmethod
    def create_link_token(self, user_id: str) -> str: ...

    @abstractmethod
    def exchange(self, public_token: str) -> LinkedAccount: ...


banking_registry: ProviderRegistry[BankingProvider] = ProviderRegistry("banking")


@banking_registry.register("mock")
class MockBanking(BankingProvider):
    name = "mock"

    def __init__(self, settings: Settings) -> None:
        pass

    def create_link_token(self, user_id: str) -> str:
        return f"mock-link-{secrets.token_urlsafe(8)}"

    def exchange(self, public_token: str) -> LinkedAccount:
        return LinkedAccount(f"mock-access-{secrets.token_urlsafe(12)}", "Test Bank", "0000")


@banking_registry.register("plaid")
class PlaidBanking(BankingProvider):
    name = "plaid"

    def __init__(self, settings: Settings) -> None:
        if not (settings.plaid_client_id and settings.plaid_secret):
            raise ProviderNotConfiguredError("Set PLAID_CLIENT_ID and PLAID_SECRET in .env")
        self._auth = {"client_id": settings.plaid_client_id, "secret": settings.plaid_secret}
        self._client = httpx.Client(base_url=f"https://{settings.plaid_env}.plaid.com", timeout=20.0)
        self._app_name = settings.app_name

    def _post(self, path: str, body: dict) -> dict:
        resp = self._client.post(path, json={**self._auth, **body})
        if resp.status_code >= 400:
            raise ValueError(f"Plaid error: {resp.json().get('error_message', resp.text[:200])}")
        return resp.json()

    def create_link_token(self, user_id: str) -> str:
        return self._post("/link/token/create", {
            "client_name": self._app_name, "language": "en", "country_codes": ["US", "CA"],
            "user": {"client_user_id": user_id}, "products": ["auth"],
        })["link_token"]

    def exchange(self, public_token: str) -> LinkedAccount:
        access = self._post("/item/public_token/exchange", {"public_token": public_token})["access_token"]
        accounts = self._post("/accounts/get", {"access_token": access})
        first = (accounts.get("accounts") or [{}])[0]
        institution = accounts.get("item", {}).get("institution_id") or "Bank"
        return LinkedAccount(access, institution, first.get("mask") or "")


@lru_cache
def get_banking() -> BankingProvider:
    settings = get_settings()
    return banking_registry.create(settings.banking_provider, settings)
