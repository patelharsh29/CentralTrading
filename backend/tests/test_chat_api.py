from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from central_trading.api.app import create_app
from central_trading.chat.service import extract_tickers


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="module")
def token(client):
    r = client.post("/api/auth/signup", json={"email": "chatter@example.com", "password": "correct-horse-1"})
    return r.json()["token"]


def test_ticker_extraction():
    assert extract_tickers("Thoughts on $nvda and BTC/USD? Also AAPL vs the CEO") == ["NVDA", "BTC/USD", "AAPL"]
    assert extract_tickers("I think AI is cool") == []  # plain uppercase words aren't tickers


def _send(client, token, conv_id, text):
    with client.stream("POST", f"/api/chat/conversations/{conv_id}/messages", json={"content": text},
                       headers={"Authorization": f"Bearer {token}"}) as r:
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1] == {"type": "done"}
    return "".join(e["text"] for e in events if e["type"] == "delta")


def test_conversation_round_trip(client, token):
    auth = {"Authorization": f"Bearer {token}"}
    conv = client.post("/api/chat/conversations", headers=auth).json()
    reply = _send(client, token, conv["id"], "Write a haiku about $AAPL")
    assert "offline mode" in reply  # mock provider in tests
    messages = client.get(f"/api/chat/conversations/{conv['id']}", headers=auth).json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Write a haiku about $AAPL"  # context is not stored in history
    listed = client.get("/api/chat/conversations", headers=auth).json()
    assert listed[0]["title"].startswith("Write a haiku")
    assert client.get("/api/chat/usage", headers=auth).json()["used"] == 1


def test_other_users_cannot_read_conversations(client, token):
    conv = client.post("/api/chat/conversations", headers={"Authorization": f"Bearer {token}"}).json()
    other = client.post("/api/auth/signup", json={"email": "snoop@example.com", "password": "correct-horse-1"}).json()["token"]
    assert client.get(f"/api/chat/conversations/{conv['id']}", headers={"Authorization": f"Bearer {other}"}).status_code == 404
