"""Password hashing, access tokens, and credential encryption.

* Passwords: Argon2id (OWASP's first recommendation), via argon2-cffi,
  with automatic rehash when parameters are upgraded.
* Access tokens: short, signed JWTs (HS256) carrying only the user id.
  Everything else (tier, master flag) is read from the DB per request,
  so a downgrade or revoked VIP status takes effect immediately.
* Third-party credentials (broker API keys, bank tokens): Fernet
  (AES-128-CBC + HMAC) at rest, key from CREDENTIAL_ENCRYPTION_KEY.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken

from ..config import get_settings

_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    if not password_hash:
        return False
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_token(user_id: str, *, purpose: str = "access", ttl: timedelta | None = None, extra: dict | None = None) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {"sub": user_id, "typ": purpose, "iat": now,
               "exp": now + (ttl or timedelta(minutes=settings.jwt_ttl_minutes)), **(extra or {})}
    return jwt.encode(payload, settings.effective_secret("jwt_secret"), algorithm="HS256")


def decode_token(token: str, *, purpose: str = "access") -> dict:
    """Raises jwt.InvalidTokenError on a bad, expired, or wrong-purpose token."""
    payload = jwt.decode(token, get_settings().effective_secret("jwt_secret"), algorithms=["HS256"])
    if payload.get("typ") != purpose:
        raise jwt.InvalidTokenError("wrong token type")
    return payload


def _fernet() -> Fernet:
    return Fernet(get_settings().effective_secret("credential_encryption_key").encode())


def encrypt_secret(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt_secret(token: str) -> str:
    try:
        return _fernet().decrypt(token.encode()).decode()
    except InvalidToken as exc:
        raise ValueError("credential could not be decrypted (key changed?)") from exc
