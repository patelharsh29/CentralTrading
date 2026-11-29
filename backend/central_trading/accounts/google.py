"""Google sign-in via the OAuth 2.0 authorization-code flow.

Server-side flow, so web and iOS share it with no SDKs: the client opens
``/api/auth/google/start``, Google redirects back to our callback, we
exchange the code, verify the ID token's signature against Google's JWKS
(audience, issuer, expiry), and send the client our own token.

The ``state`` parameter is a short-lived signed JWT carrying the chosen
tier and client type. This defends against CSRF and keeps "pick a plan
first" working for Google signups as well.
"""

from __future__ import annotations

from datetime import timedelta
from urllib.parse import urlencode

import httpx
import jwt

from ..config import Settings
from ..providers import ProviderNotConfiguredError
from .security import create_token, decode_token

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
ISSUERS = ("https://accounts.google.com", "accounts.google.com")

_jwks_client: jwt.PyJWKClient | None = None


def _redirect_uri(settings: Settings) -> str:
    return f"{settings.public_api_url}/api/auth/google/callback"


def authorization_url(settings: Settings, tier: str, client: str) -> str:
    if not settings.google_auth_configured:
        raise ProviderNotConfiguredError("Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to enable Google sign-in")
    state = create_token("google-oauth", purpose="oauth_state", ttl=timedelta(minutes=10),
                         extra={"tier": tier, "client": client})
    return AUTH_URL + "?" + urlencode({
        "client_id": settings.google_client_id, "redirect_uri": _redirect_uri(settings),
        "response_type": "code", "scope": "openid email profile", "state": state, "prompt": "select_account",
    })


def parse_state(state: str) -> dict:
    return decode_token(state, purpose="oauth_state")


def exchange_code(settings: Settings, code: str) -> dict:
    """Return verified ID-token claims: email, sub, name."""
    global _jwks_client
    resp = httpx.post(TOKEN_URL, data={
        "code": code, "client_id": settings.google_client_id, "client_secret": settings.google_client_secret,
        "redirect_uri": _redirect_uri(settings), "grant_type": "authorization_code",
    }, timeout=15)
    resp.raise_for_status()
    id_token = resp.json()["id_token"]
    _jwks_client = _jwks_client or jwt.PyJWKClient(JWKS_URL)
    key = _jwks_client.get_signing_key_from_jwt(id_token)
    claims = jwt.decode(id_token, key.key, algorithms=["RS256"], audience=settings.google_client_id, issuer=ISSUERS)
    if not claims.get("email_verified"):
        raise jwt.InvalidTokenError("Google email not verified")
    return claims
