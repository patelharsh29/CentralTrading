from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from central_trading.accounts.fees import performance_fee
from central_trading.api.app import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _signup(client, email, tier="free", password="correct-horse-1"):
    return client.post("/api/auth/signup", json={"email": email, "password": password, "display_name": "T", "tier": tier})


def _pay_mock_checkout(client, checkout_url: str) -> str:
    """Walk the mock hosted page like a browser; return the session id the client receives."""
    path = urlparse(checkout_url).path
    assert client.get(path).status_code == 200
    paid = client.post(path, data={"action": "pay"}, follow_redirects=False)
    assert paid.status_code == 303
    bounce = client.get(urlparse(paid.headers["location"]).path + "?" + urlparse(paid.headers["location"]).query,
                        follow_redirects=False)
    final = urlparse(bounce.headers["location"])
    assert final.path == "/checkout/complete"
    return parse_qs(final.query)["session_id"][0]


def test_config_exposes_flags_and_tiers(client):
    body = client.get("/api/config").json()
    assert {t["id"] for t in body["tiers"]} == {"free", "pro", "elite"}
    assert body["flags"]["performance_fee"] is False  # legal gate stays off by default


def test_free_signup_login_and_profile(client):
    r = _signup(client, "free@example.com")
    assert r.status_code == 201 and r.json()["status"] == "active"
    assert _signup(client, "FREE@example.com").status_code == 409  # emails are case-insensitive
    assert client.post("/api/auth/login", json={"email": "free@example.com", "password": "wrong-pass"}).status_code == 401
    token = client.post("/api/auth/login", json={"email": "free@example.com", "password": "correct-horse-1"}).json()["token"]
    me = client.patch("/api/auth/me", json={"display_name": "Renamed"}, headers=_auth(token)).json()
    assert me["display_name"] == "Renamed" and me["tier"] == "free" and me["fee_pct"] == 5.0


def test_paid_signup_creates_account_only_after_payment(client):
    r = _signup(client, "pro@example.com", tier="pro").json()
    assert r["status"] == "payment_required" and r["token"] is None
    # No account yet - logging in must fail until checkout completes.
    assert client.post("/api/auth/login", json={"email": "pro@example.com", "password": "correct-horse-1"}).status_code == 401

    session_id = _pay_mock_checkout(client, r["checkout_url"])
    done = client.post("/api/billing/checkout/complete", json={"session_id": session_id}).json()
    assert done["user"]["tier"] == "pro" and done["token"]
    again = client.post("/api/billing/checkout/complete", json={"session_id": session_id}).json()
    assert again["user"]["id"] == done["user"]["id"]  # idempotent (redirect + webhook)


def test_unpaid_checkout_is_rejected(client):
    r = _signup(client, "unpaid@example.com", tier="elite").json()
    session_id = urlparse(r["checkout_url"]).path.rsplit("/", 1)[-1]
    assert client.post("/api/billing/checkout/complete", json={"session_id": session_id}).status_code == 402


def test_upgrade_then_downgrade(client):
    token = _signup(client, "mover@example.com").json()["token"]
    up = client.post("/api/billing/change-tier", json={"tier": "elite"}, headers=_auth(token)).json()
    assert up["status"] == "payment_required"
    session_id = _pay_mock_checkout(client, up["checkout_url"])
    assert client.post("/api/billing/checkout/complete", json={"session_id": session_id}).json()["user"]["tier"] == "elite"
    down = client.post("/api/billing/change-tier", json={"tier": "free"}, headers=_auth(token)).json()
    assert down["status"] == "updated" and down["user"]["tier"] == "free"


def test_master_sets_vip_fees(client):
    master = _signup(client, "owner@example.com").json()
    assert master["user"]["is_master"] and master["user"]["fee_pct"] == 0.0
    other = _signup(client, "vip@example.com").json()
    assert client.get("/api/admin/users", headers=_auth(other["token"])).status_code == 403

    url = f"/api/admin/users/{other['user']['id']}/fee"
    vip = client.put(url, json={"fee_pct": 2.5}, headers=_auth(master["token"])).json()
    assert vip["is_vip"] and vip["fee_pct"] == 2.5
    assert client.put(url, json={"fee_pct": 9}, headers=_auth(master["token"])).status_code == 400
    cleared = client.put(url, json={"fee_pct": None}, headers=_auth(master["token"])).json()
    assert not cleared["is_vip"] and cleared["fee_pct"] == 5.0


def test_high_water_mark_fee():
    # Start 100k, gain to 110k (fee on 10k), fall to 105k (no fee), recover to 112k (fee on 2k only).
    series = [(100_000, 0), (110_000, 0), (105_000, 0), (112_000, 0)]
    assert performance_fee(series, 5.0).fee == pytest.approx(600.0)
    # A 50k deposit is not profit.
    assert performance_fee([(100_000, 0), (150_000, 50_000)], 5.0).fee == 0.0


def test_concurrent_duplicate_signup_is_409_not_500(client, monkeypatch):
    """Both racing signups pass the existence check; the unique index must still yield a clean 409."""
    from central_trading.accounts import service

    assert _signup(client, "race@example.com").status_code == 201
    monkeypatch.setattr(service, "find_user_by_email", lambda db, email: None)  # simulate the race window
    r = _signup(client, "race@example.com")
    assert r.status_code == 409
    assert "already exists" in r.json()["detail"]
