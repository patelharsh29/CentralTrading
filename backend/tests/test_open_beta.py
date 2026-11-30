"""Open beta: free signups (and returning Free users) get the hidden "beta" plan.

Paper trading costs nothing, so the beta unlocks every paper feature; chat
keeps Free's cap and model because each message is a paid API call.
"""

from __future__ import annotations

from central_trading.accounts.tiers import TIERS, get_tier, model_for, signup_tier, tier_catalogue
from central_trading.config import get_settings


def _settings(open_beta: bool):
    return get_settings().model_copy(update={"flag_open_beta": open_beta})


def test_signup_tier_only_changes_free_during_the_beta():
    assert signup_tier("free", _settings(True)) == "beta"
    assert signup_tier("pro", _settings(True)) == "pro"
    assert signup_tier("free", _settings(False)) == "free"


def test_beta_unlocks_paper_features_but_keeps_free_chat_costs():
    beta, free, pro = get_tier("beta"), TIERS["free"], TIERS["pro"]
    assert beta.ml_signals and not beta.live_trading and not beta.is_paid
    assert beta.max_strategies == pro.max_strategies
    assert beta.chat_messages_per_day == free.chat_messages_per_day
    s = get_settings()
    assert model_for("beta", s) == model_for("free", s)


def test_beta_plan_listed_only_during_the_beta():
    assert "beta" not in {t["id"] for t in tier_catalogue(False)}
    assert "beta" in {t["id"] for t in tier_catalogue(True)}


def test_signup_and_login_join_the_beta(monkeypatch):
    from fastapi.testclient import TestClient

    from central_trading.api.app import create_app
    from central_trading.config import get_settings as gs

    with TestClient(create_app()) as client:
        r = client.post("/api/auth/signup", json={"email": "before-beta@example.com", "password": "pw-123456789"})
        assert r.json()["user"]["tier"] == "free"
        monkeypatch.setenv("FLAG_OPEN_BETA", "true")
        gs.cache_clear()
        try:
            r = client.post("/api/auth/signup", json={"email": "beta@example.com", "password": "pw-123456789"})
            assert r.json()["user"]["tier"] == "beta"
            h = {"Authorization": f"Bearer {r.json()['token']}"}
            assert client.get("/api/options/scan", headers=h).status_code == 200
            assert client.get("/api/auto/stocks/model", headers=h).status_code == 200
            r = client.post("/api/auth/login", json={"email": "before-beta@example.com", "password": "pw-123456789"})
            assert r.json()["user"]["tier"] == "beta"
        finally:
            monkeypatch.delenv("FLAG_OPEN_BETA")
            gs.cache_clear()
