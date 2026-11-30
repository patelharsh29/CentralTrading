"""Strategy chat: offline command parsing, diffs, proposals, apply/dismiss, and the LLM path.

Everything runs offline: the mock LLM (``LLM_PROVIDER=mock``) makes the
service use its deterministic command parser, and the LLM path is tested
with a scripted fake provider. Market data is synthetic.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from central_trading.accounts.models import User
from central_trading.api.app import create_app
from central_trading.autotrader.models import AutoTrader, ModelRun
from central_trading.autotrader.schemas import AutoTraderSettings
from central_trading.config import get_settings
from central_trading.db import session_scope
from central_trading.llm import LLMError, LLMNotAvailableError
from central_trading.practice.models import PracticeStrategy
from central_trading.practice.program import Exit, Leg, Program, Size, Trigger, peak_rule_text
from central_trading.strategy_chat import service as sc
from central_trading.strategy_chat.models import StrategyChatMessage, StrategyProposal
from central_trading.practice.compiler import render_readback
from central_trading.strategy_chat.service import (
    StrategyChatService,
    diff_programs,
    diff_settings,
    parse_auto_command,
    parse_practice_command,
    reply_schema,
)
from central_trading.trading.models import OrderRecord


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


_counter = iter(range(10_000))


def _signup(client) -> tuple[dict, str]:
    email = f"sc-{next(_counter)}-{datetime.now().timestamp():.0f}@example.com"
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    with session_scope() as db:
        uid = db.scalar(select(User.id).where(User.email == email))
    return {"Authorization": f"Bearer {token}"}, uid


def _program(readback: bool = True, **leg_overrides) -> dict:
    # ``readback=False`` for deliberately invalid programs: the readback renderer
    # assumes a program that already passed ``finalize_program`` (e.g. it formats
    # every exit's value), so it can't describe one that is missing a value.
    leg = {"symbol": "AAPL", "size": {"type": "dollars", "value": 5000},
           "exits": [{"type": "stop_loss_pct", "value": 10}], **leg_overrides}
    p = Program(asset_class="stocks", legs=[Leg.model_validate(leg)])
    if readback:
        p.readback = render_readback(p)
    return p.model_dump(mode="json", exclude_none=True)


def _practice(uid: str, program: dict | None = None, status: str = "active", state: dict | None = None,
              asset_class: str = "stocks") -> str:
    with session_scope() as db:
        s = PracticeStrategy(user_id=uid, asset_class=asset_class, name="Apple plan",
                             instructions="Buy $5k of Apple, stop loss 10%", program=program or _program(),
                             status=status, state=state if state is not None else
                             {"AAPL": {"status": "holding", "qty": 25.0, "entry_price": 200.0, "entry_date": "2026-11-01",
                                       "high_since_entry": 210.0}})
        db.add(s)
        db.flush()
        return s.id


def _trader(uid: str, status: str = "active", asset_class: str = "stocks", holdings: dict | None = None, **settings) -> str:
    cfg = AutoTraderSettings(allocation=10_000, **settings).model_dump(mode="json")
    with session_scope() as db:
        t = AutoTrader(user_id=uid, asset_class=asset_class, status=status, settings=cfg,
                       holdings=holdings if holdings is not None else {"TSLA": 5.0, "MSFT": 3.0},
                       started_value=10_000)
        db.add(t)
        db.flush()
        return t.id


def _say(client, h, kind, tid, text) -> dict:
    r = client.post(f"/api/strategy-chat/{kind}/{tid}/messages", json={"content": text}, headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def _load(model, oid):
    with session_scope() as db:
        return db.get(model, oid)


class FakeLLM:
    """Scripted ``complete_json``: returns queued answers and records every request."""

    name = "fake"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def complete_json(self, messages, *, schema, model, system=None, effort=None, max_tokens=16000):
        self.calls.append({"messages": messages, "schema": schema, "system": system})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def complete(self, *a, **k):  # pragma: no cover - not used by strategy chat
        raise NotImplementedError

    def stream(self, *a, **k):  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Readback and diffs
# ---------------------------------------------------------------------------
def test_rule_sentences_match_the_compiler_readback():
    """Diff lines reuse the compiler's sentences, so the card reads like the approved readback."""
    from central_trading.practice.compiler import exit_text as compiler_exit_text

    peak = Exit(type="sell_at_peak", sensitivity="normal")
    assert sc.exit_text(peak) == compiler_exit_text(peak) and peak_rule_text("normal").removeprefix("sell ") in sc.exit_text(peak)
    # A stored rule without a window still reads sensibly.
    assert "20-day" in sc.trigger_text(Trigger(type="below_moving_average"))
    assert "14-day RSI" in sc.exit_text(Exit(type="rsi_above", value=75))
    leg = Leg(symbol="aapl", size=Size(type="dollars", value=5000), entry=[Trigger(type="price_at_or_below", value=180)])
    assert sc.entry_text(leg) == "when its price is at or below $180.00"
    assert sc.size_text(Size(type="shares", value=0.5), "BTC/USD") == "0.5 units of BTC/USD"


def test_program_diff_pairs_changed_exits_and_flags_held_positions():
    old = Program.model_validate(_program())
    new = old.model_copy(deep=True)
    new.legs[0].exits = [Exit(type="stop_loss_pct", value=8), Exit(type="take_profit_pct", value=25)]
    new.legs[0].size = Size(type="dollars", value=8000)
    state = {"AAPL": {"status": "holding", "qty": 25}}
    lines = diff_programs(old, new, state)
    assert any(line.startswith("AAPL stop loss:") and "10%" in line and "8%" in line and "hold now" in line
               for line in lines)
    assert any("add exit" in line and "25%" in line for line in lines)
    assert any("size: $5,000 of AAPL -> $8,000 of AAPL" in line and "next buy" in line for line in lines)
    assert diff_programs(old, old.model_copy(deep=True), state) == []


def test_program_diff_add_and_remove_legs_warns_about_orphaned_position():
    old = Program.model_validate(_program())
    new = Program(asset_class="stocks", legs=[Leg(symbol="MSFT", size=Size(type="dollars", value=1000))])
    lines = diff_programs(old, new, {"AAPL": {"status": "holding", "qty": 25}})
    assert any(line.startswith("Add MSFT") for line in lines)
    removal = next(line for line in lines if line.startswith("Remove AAPL"))
    assert "25 shares" in removal and "no longer managed" in removal


def test_settings_diff_shows_vol_targets_and_held_exclusions():
    old = AutoTraderSettings(allocation=10_000)
    new = AutoTraderSettings(allocation=15_000, risk_level="conservative", exclude=["tsla"], max_positions=10)
    lines = diff_settings("stocks", old, new, {"TSLA": 5.0})
    assert "Money to invest: $10,000 -> $15,000." in lines
    assert any("moderate -> conservative" in line and "15% -> 10%" in line for line in lines)
    assert any(line.startswith("Never buy TSLA") and "sold at the next rebalance" in line for line in lines)
    assert "Most holdings at once: 15 -> 10." in lines


def _walk(schema: dict):
    yield schema
    for value in schema.values():
        if isinstance(value, dict):
            yield from _walk(value)
        elif isinstance(value, list):
            for v in value:
                if isinstance(v, dict):
                    yield from _walk(v)


@pytest.mark.parametrize("kind", ["practice", "auto"])
def test_reply_schema_is_valid_for_structured_outputs(kind):
    """Structured outputs need every property required and no extra properties, at every level."""
    schema = reply_schema(kind)
    objects = [s for s in _walk(schema) if s.get("type") == "object"]
    assert len(objects) >= 3
    for obj in objects:
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])
    change = schema["properties"]["change"]["anyOf"][0]["properties"]
    assert ("program" in change) == (kind == "practice") and ("settings" in change) == (kind == "auto")
    json.dumps(schema)


# ---------------------------------------------------------------------------
# Deterministic command parser
# ---------------------------------------------------------------------------
def test_practice_parser_exit_commands():
    prog = Program.model_validate(_program())
    d, seen = parse_practice_command("add a stop loss 8% and take profit at 20%", prog, "active")
    exits = {e.type: e.value for e in d.program.legs[0].exits}
    assert exits == {"stop_loss_pct": 8.0, "take_profit_pct": 20.0} and "stop loss" in seen
    d, _ = parse_practice_command("use a trailing stop loss of 12%", prog, "active")
    exits = {e.type: e.value for e in d.program.legs[0].exits}
    assert exits == {"stop_loss_pct": 10.0, "trailing_stop_pct": 12.0}  # the 10% stop is untouched
    d, _ = parse_practice_command("sell if it drops 7%", prog, "active")
    assert d.program.legs[0].exits[0].value == 7.0
    d, _ = parse_practice_command("remove the stop loss and sell at the peak, but give it room", prog, "active")
    assert [(e.type, e.sensitivity) for e in d.program.legs[0].exits] == [("sell_at_peak", "loose")]


def test_practice_parser_targets_named_legs_and_status():
    prog = Program(asset_class="stocks", legs=[Leg(symbol="AAPL", size=Size(type="dollars", value=1000)),
                                               Leg(symbol="MSFT", size=Size(type="dollars", value=1000))])
    d, _ = parse_practice_command("stop loss 5% on msft", prog, "active")
    assert d.program.legs[0].exits == [] and d.program.legs[1].exits[0].value == 5.0
    d, _ = parse_practice_command("remove AAPL", prog, "active")
    assert [leg.symbol for leg in d.program.legs] == ["MSFT"]
    d, _ = parse_practice_command("please pause", prog, "active")
    assert d.action == "pause" and d.program is None
    d, _ = parse_practice_command("pause", prog, "paused")
    assert d.action == "none"  # already paused
    d, _ = parse_practice_command("resume", prog, "paused")
    assert d.action == "resume"
    d, seen = parse_practice_command("be more aggressive", prog, "active")
    assert d.empty and "no risk level" in d.notes[0]


def test_auto_parser_commands():
    s = AutoTraderSettings(allocation=10_000)
    d, _ = parse_auto_command("exclude TSLA and NVDA, max 8 positions", s, "active", "stocks")
    assert d.settings.exclude == ["NVDA", "TSLA"] and d.settings.max_positions == 8
    d, _ = parse_auto_command("exclude tsla from now on", s, "active", "stocks")
    assert d.settings.exclude == ["TSLA"]
    d, _ = parse_auto_command("be less aggressive", s.model_copy(update={"risk_level": "aggressive"}), "active", "stocks")
    assert d.settings.risk_level == "moderate"
    d, _ = parse_auto_command("risk conservative", s, "active", "stocks")
    assert d.settings.risk_level == "conservative"
    d, _ = parse_auto_command("set the allocation to $20k and rebalance every 10 days", s, "active", "stocks")
    assert d.settings.allocation == 20_000 and d.settings.rebalance_days == 10
    d, _ = parse_auto_command("stop the auto-trader and sell everything", s, "active", "stocks")
    assert d.action == "stop"
    d, _ = parse_auto_command("add a stop loss 5%", s, "active", "stocks")
    assert d.empty and "Practice strategy" in d.notes[0]  # the auto-trader doesn't do per-stock stops
    d, _ = parse_auto_command("exclude AAPL", s, "active", "crypto")
    assert d.empty and "isn't traded" in d.notes[0]
    d, _ = parse_auto_command("exclude doge", s, "active", "crypto")
    assert d.settings.exclude == ["DOGE/USD"]
    excl = s.model_copy(update={"exclude": ["TSLA"]})
    d, _ = parse_auto_command("you can buy TSLA again, allow TSLA", excl, "active", "stocks")
    assert d.settings.exclude == []
    d, _ = parse_auto_command("max 99 positions", s, "active", "stocks")
    assert d.settings is None and "out of range" in d.notes[0]


def test_tiny_percent_warning():
    tiny = Program.model_validate(_program(exits=[{"type": "stop_loss_pct", "value": 0.08}]))
    assert "did you mean 8%" in sc.tiny_percent_warnings(tiny)[0]


@pytest.mark.parametrize("leg_change, msg", [
    ({"exits": [{"type": "stop_loss_pct", "value": 150}]}, "between 0 and 100"),
    ({"exits": [{"type": "take_profit_pct"}]}, "positive value"),
    ({"entry": [{"type": "rsi_below", "value": 130}]}, "RSI"),
    ({"entry": [{"type": "on_or_after_date", "date": "next week"}]}, "YYYY-MM-DD"),
    ({"size": {"type": "percent_of_cash", "value": 150}}, "100% of cash"),
])
def test_invalid_programs_are_rejected_with_reasons(client, leg_change, msg):
    _, uid = _signup(client)
    sid = _practice(uid)
    cm, svc = _svc(uid, FakeLLM())
    try:
        with pytest.raises(sc.StrategyChatError, match=msg):
            svc._validate_program(svc.target("practice", sid),
                                  Program.model_validate(_program(readback=False, **leg_change)))
        fixed = svc._validate_program(svc.target("practice", sid),
                                      Program.model_validate(_program(exits=[{"type": "sell_at_peak"}])))
        assert fixed.legs[0].exits[0].sensitivity == "normal"  # defaults filled explicitly
        assert any("sensitivity" in a for a in fixed.assumptions) and fixed.readback == render_readback(fixed)
    finally:
        cm.__exit__(None, None, None)


def test_auto_stop_needs_an_explicit_object():
    s = AutoTraderSettings(allocation=10_000)
    assert parse_auto_command("stop it from buying so much", s, "active", "stocks")[0].action == "none"
    assert parse_auto_command("close all positions", s, "active", "stocks")[0].action == "stop"


# ---------------------------------------------------------------------------
# API: practice strategies (offline)
# ---------------------------------------------------------------------------
def test_practice_chat_propose_apply_round_trip(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    assert client.get(f"/api/strategy-chat/practice/{sid}/messages", headers=h).json() == {"messages": []}

    out = _say(client, h, "practice", sid, "Add a stop loss 8% and take profit 25%")
    prop = out["proposal"]
    assert prop and prop["status"] == "pending" and "base" not in prop["payload"]
    assert any("stop loss" in c and "8%" in c and "hold now" in c for c in prop["changes"])
    assert "Apply" in out["reply"]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"]
    assert out["messages"][1]["proposal"]["id"] == prop["id"]
    # Nothing changed yet: proposals need confirmation.
    assert _load(PracticeStrategy, sid).program["legs"][0]["exits"] == [{"type": "stop_loss_pct", "value": 10.0}]

    r = client.post(f"/api/strategy-chat/proposals/{prop['id']}/apply", headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applied"] is True and body["target"]["id"] == sid
    exits = {e["type"]: e["value"] for e in body["target"]["program"]["legs"][0]["exits"]}
    assert exits == {"stop_loss_pct": 8.0, "take_profit_pct": 25.0}
    assert body["target"]["state"]["AAPL"]["status"] == "holding"  # live state kept for symbols still present
    assert body["target"]["program"]["readback"] == render_readback(Program.model_validate(body["target"]["program"]))
    assert any("8%" in line for line in body["target"]["program"]["readback"])

    again = client.post(f"/api/strategy-chat/proposals/{prop['id']}/apply", headers=h)
    assert again.status_code == 409 and "already applied" in again.json()["detail"]
    history = client.get(f"/api/strategy-chat/practice/{sid}/messages", headers=h).json()["messages"]
    assert history[-1]["content"].startswith("Applied:")
    assert history[1]["proposal"]["status"] == "applied"


def test_stale_and_superseded_proposals(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    first = _say(client, h, "practice", sid, "stop loss 5%")["proposal"]
    second = _say(client, h, "practice", sid, "take profit 30%")["proposal"]
    assert _load(StrategyProposal, first["id"]).status == "dismissed"  # replaced by the newer proposal
    assert client.post(f"/api/strategy-chat/proposals/{first['id']}/apply", headers=h).status_code == 409

    # Someone edits the program after the proposal was made: applying would undo that edit.
    with session_scope() as db:
        db.get(PracticeStrategy, sid).program = _program(exits=[{"type": "stop_loss_pct", "value": 3}])
    r = client.post(f"/api/strategy-chat/proposals/{second['id']}/apply", headers=h)
    assert r.status_code == 409 and "changed" in r.json()["detail"]

    third = _say(client, h, "practice", sid, "take profit 30%")["proposal"]
    d = client.post(f"/api/strategy-chat/proposals/{third['id']}/dismiss", headers=h)
    assert d.status_code == 200 and d.json()["proposal"]["status"] == "dismissed"
    assert client.post(f"/api/strategy-chat/proposals/{third['id']}/apply", headers=h).status_code == 409


def test_practice_pause_resume_and_removing_held_leg(client):
    h, uid = _signup(client)
    prog = Program(asset_class="stocks", legs=[
        Leg(symbol="AAPL", size=Size(type="dollars", value=1000)), Leg(symbol="MSFT", size=Size(type="dollars", value=1000))])
    sid = _practice(uid, program=prog.model_dump(mode="json"),
                    state={"AAPL": {"status": "holding", "qty": 4.0, "entry_price": 250.0}, "MSFT": {"status": "waiting"}})
    out = _say(client, h, "practice", sid, "pause")
    assert out["proposal"]["payload"]["action"] == "pause"
    client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert _load(PracticeStrategy, sid).status == "paused"

    out = _say(client, h, "practice", sid, "pause")
    assert out["proposal"] is None and "nothing to change" in out["reply"]

    out = _say(client, h, "practice", sid, "remove AAPL and resume")
    assert any("Remove AAPL" in c and "no longer managed" in c for c in out["proposal"]["changes"])
    target = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h).json()["target"]
    assert [leg["symbol"] for leg in target["program"]["legs"]] == ["MSFT"]
    assert set(target["state"]) == {"MSFT"} and target["status"] == "active"


def test_finished_strategy_with_new_work_becomes_paused(client):
    h, uid = _signup(client)
    sid = _practice(uid, status="finished",
                    state={"AAPL": {"status": "sold", "qty": 25.0, "exit_price": 230.0, "exit_reason": "stop loss"}})
    out = _say(client, h, "practice", sid, "take profit 15%")
    # AAPL is sold, so nothing is pending: the plan stays finished.
    target = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h).json()["target"]
    assert target["status"] == "finished"
    with session_scope() as db:
        s = db.get(PracticeStrategy, sid)
        s.state = {}
    out = _say(client, h, "practice", sid, "stop loss 4%")
    target = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h).json()["target"]
    assert target["status"] == "paused"


def test_offline_question_gets_status_not_a_proposal(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    out = _say(client, h, "practice", sid, "Why did you sell at the peak?")
    assert out["proposal"] is None
    assert "offline" in out["reply"] and "AAPL: holding" in out["reply"]
    out = _say(client, h, "practice", sid, "stop loss 150%")
    assert out["proposal"] is None and "can't make that change" in out["reply"] and "between 0 and 100" in out["reply"]
    out = _say(client, h, "practice", sid, "hello there")
    assert out["proposal"] is None and "simple commands" in out["reply"]


def test_ownership_and_validation(client):
    h, uid = _signup(client)
    other_h, _ = _signup(client)
    sid = _practice(uid)
    prop = _say(client, h, "practice", sid, "stop loss 6%")["proposal"]
    assert client.get(f"/api/strategy-chat/practice/{sid}/messages", headers=other_h).status_code == 404
    assert client.post(f"/api/strategy-chat/practice/{sid}/messages", json={"content": "pause"},
                       headers=other_h).status_code == 404
    assert client.post(f"/api/strategy-chat/proposals/{prop['id']}/apply", headers=other_h).status_code == 404
    assert client.get(f"/api/strategy-chat/auto/{sid}/messages", headers=h).status_code == 404  # wrong type
    assert client.get(f"/api/strategy-chat/bogus/{sid}/messages", headers=h).status_code == 422
    assert client.post(f"/api/strategy-chat/practice/{sid}/messages", json={"content": ""}, headers=h).status_code == 422
    assert client.get(f"/api/strategy-chat/practice/{sid}/messages").status_code == 401


def test_daily_message_limit(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    with session_scope() as db:
        for _ in range(30):  # the free tier allows 30 messages a day
            db.add(StrategyChatMessage(user_id=uid, target_type="practice", target_id=sid, role="user", content="x"))
    r = client.post(f"/api/strategy-chat/practice/{sid}/messages", json={"content": "pause"}, headers=h)
    assert r.status_code == 429 and "limit" in r.json()["detail"]


# ---------------------------------------------------------------------------
# API: auto-traders (offline)
# ---------------------------------------------------------------------------
def test_auto_chat_settings_and_actions(client, monkeypatch):
    h, uid = _signup(client)
    tid = _trader(uid)
    out = _say(client, h, "auto", tid, "exclude TSLA and be more conservative")
    changes = out["proposal"]["changes"]
    assert any(c.startswith("Never buy TSLA") and "sold at the next rebalance" in c for c in changes)
    assert any("moderate -> conservative" in c for c in changes)
    r = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert r.status_code == 200, r.text
    target = r.json()["target"]
    assert target["settings"]["exclude"] == ["TSLA"] and target["settings"]["risk_level"] == "conservative"
    assert {row["symbol"] for row in target["holdings"]} == {"TSLA", "MSFT"}
    assert target["value"] > 0 and abs(sum(row["weight"] for row in target["holdings"]) - 1) < 1e-3

    out = _say(client, h, "auto", tid, "pause")
    client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert _load(AutoTrader, tid).status == "paused"
    out = _say(client, h, "auto", tid, "resume trading")
    client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert _load(AutoTrader, tid).status == "active"

    # Stop sells holdings, so it is delegated to the auto-trader service.
    stopped: list[str] = []

    def fake_stop(trader):
        stopped.append(trader.id)
        trader.status, trader.holdings = "stopped", {}

    out = _say(client, h, "auto", tid, "stop trading and sell everything")
    assert any("sell all 2 holdings" in c for c in out["proposal"]["changes"])
    monkeypatch.setattr(StrategyChatService, "_autotrader_stop", lambda self: None)
    r = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert r.status_code == 503 and _load(AutoTrader, tid).status == "active"
    monkeypatch.setattr(StrategyChatService, "_autotrader_stop", lambda self: fake_stop)
    r = client.post(f"/api/strategy-chat/proposals/{out['proposal']['id']}/apply", headers=h)
    assert r.status_code == 200 and stopped == [tid] and r.json()["target"]["status"] == "stopped"

    out = _say(client, h, "auto", tid, "risk aggressive")
    assert out["proposal"] is None and "stopped" in out["reply"]


def test_auto_allocation_above_equity_is_warned(client):
    h, uid = _signup(client)
    tid = _trader(uid, holdings={})
    out = _say(client, h, "auto", tid, "invest $500k")
    changes = out["proposal"]["changes"]
    assert "Money to invest: $10,000 -> $500,000." in changes
    assert any("less than $500,000" in c for c in changes)  # paper account starts with $100k


# ---------------------------------------------------------------------------
# LLM path (scripted fake provider)
# ---------------------------------------------------------------------------
def _llm_program(**changes) -> dict:
    """A program as the model would return it (nullable fields present)."""
    leg = {"symbol": "AAPL", "size": {"type": "dollars", "value": 5000}, "entry": [],
           "exits": [{"type": "stop_loss_pct", "value": 10, "window": None, "date": None, "sensitivity": None}],
           "repeat": False}
    leg.update(changes)
    return {"legs": [leg], "readback": ["Buy $5,000 of AAPL right away.", "Sell if it falls 5% below the buy price."],
            "unsupported": [], "assumptions": []}


def _svc(uid: str, llm) -> tuple:
    db_cm = session_scope()
    db = db_cm.__enter__()
    user = db.get(User, uid)
    return db_cm, StrategyChatService(db, get_settings(), user, llm=llm)


def test_llm_question_answer_uses_live_context(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    with session_scope() as db:
        db.add(OrderRecord(user_id=uid, strategy_id=sid, broker="paper", symbol="AAPL", side="buy", qty=25,
                           notional=5000, status="filled", reason="entry: now"))
    llm = FakeLLM({"reply": "I bought 25 shares on Nov 1 because the plan says buy right away.", "change": None})
    cm, svc = _svc(uid, llm)
    try:
        out = svc.send("practice", sid, "Why did you buy this?")
    finally:
        cm.__exit__(None, None, None)
    assert out["proposal"] is None and out["reply"].startswith("I bought 25 shares")
    call = llm.calls[0]
    assert "rule program" in call["system"] and call["schema"] == reply_schema("practice")
    turn = call["messages"][-1].content
    ctx = json.loads(turn.split("```json\n", 1)[1].split("\n```", 1)[0])
    pos = ctx["positions"][0]
    assert pos["symbol"] == "AAPL" and pos["status"] == "holding" and pos["price"] > 0
    assert pos["unrealized_pct"] is not None and ctx["recent_orders"][0]["reason"] == "entry: now"
    assert turn.endswith("User: Why did you buy this?")


def test_llm_change_uses_computed_diff_and_repairs_invalid_output(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    bad = {"reply": "Switching to Bitcoin.", "change": {
        "summary": "Use BTC", "changes": ["whatever"], "action": "none",
        "program": _llm_program(symbol="BTC/USD")}}  # crypto symbol on a stock plan -> rejected
    good = {"reply": "Here's a tighter 5% stop loss on Apple.", "change": {
        "summary": "Tighten AAPL stop loss to 5%", "changes": ["the model's own text is ignored"], "action": "none",
        "program": _llm_program(exits=[{"type": "stop_loss_pct", "value": 5, "window": None, "date": None,
                                        "sensitivity": None}])}}
    llm = FakeLLM(bad, good)
    cm, svc = _svc(uid, llm)
    try:
        out = svc.send("practice", sid, "tighten the stop to 5%")
    finally:
        cm.__exit__(None, None, None)
    assert len(llm.calls) == 2 and "isn't a stocks symbol" in llm.calls[1]["messages"][-1].content
    prop = out["proposal"]
    assert prop["summary"] == "Tighten AAPL stop loss to 5%"
    assert prop["changes"][0].startswith("AAPL stop loss:") and "the model's own text" not in " ".join(prop["changes"])
    # The readback is regenerated from the rules, not copied from the model's prose.
    readback = prop["payload"]["program"]["readback"]
    assert readback == render_readback(Program.model_validate(prop["payload"]["program"]))
    assert "Sell if it falls 5% below the buy price." not in readback and any("5%" in line for line in readback)


def test_llm_double_failure_and_noop_changes(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    bad = {"reply": "Done.", "change": {"summary": "x", "changes": [], "action": "none",
                                        "program": _llm_program(size={"type": "dollars", "value": -5})}}
    cm, svc = _svc(uid, FakeLLM(bad, bad))
    try:
        out = svc.send("practice", sid, "spend minus five dollars")
        assert out["proposal"] is None and "couldn't turn that into a valid change" in out["reply"]
        # A "change" identical to the current plan, flagged unsupported, is reported as such.
        same = {"reply": "I can't sell half a position.", "change": {
            "summary": "Sell half", "changes": [], "action": "none",
            "program": {**_llm_program(), "unsupported": ["selling half of the position"]}}}
        svc._llm = FakeLLM(same)
        out = svc.send("practice", sid, "sell half if it drops 5%")
        assert out["proposal"] is None and "Can't do exactly: selling half of the position" in out["reply"]
    finally:
        cm.__exit__(None, None, None)


def test_llm_errors_fall_back_to_command_parser(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    cm, svc = _svc(uid, FakeLLM(LLMError("boom")))
    try:
        out = svc.send("practice", sid, "stop loss 7%")
        assert out["proposal"]["changes"][0].startswith("AAPL stop loss:")
        svc._llm = FakeLLM(LLMNotAvailableError("none"))
        out = svc.send("practice", sid, "tell me a joke")
        assert out["proposal"] is None and "offline" in out["reply"]
    finally:
        cm.__exit__(None, None, None)


def test_llm_auto_context_includes_model_picks_and_validates_settings(client):
    h, uid = _signup(client)
    tid = _trader(uid, holdings={"NVDA": 2.0})
    with session_scope() as db:
        db.add(ModelRun(asset_class="stocks", kind="picks", created_at=datetime.now(timezone.utc), result={
            "as_of": "2026-11-28", "model_used": "factor_rules", "skill": False, "universe_size": 500,
            "track_record": {"mean_ic": 0.01, "t_stat": 0.8},
            "picks": [{"symbol": "NVDA", "name": "NVIDIA", "rank": 1, "percentile": 100.0, "score": 2.1,
                       "expected_edge_annual": None, "drivers": [{"factor": "mom_12_1", "value": 0.5, "effect": "+"}]}]}))
    settings = AutoTraderSettings(allocation=10_000).model_dump(mode="json")
    wrong = {"reply": "Excluding Bitcoin.", "change": {"summary": "x", "changes": [], "action": "none",
                                                       "settings": {**settings, "exclude": ["BTC/USD"]}}}
    fixed = {"reply": "I'll keep it to 10 holdings and pause.", "change": {
        "summary": "10 holdings, then pause", "changes": [], "action": "pause",
        "settings": {**settings, "max_positions": 10}}}
    llm = FakeLLM(wrong, fixed)
    cm, svc = _svc(uid, llm)
    try:
        out = svc.send("auto", tid, "fewer holdings and pause it")
    finally:
        cm.__exit__(None, None, None)
    ctx = json.loads(llm.calls[0]["messages"][-1].content.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert ctx["model"]["skill"] is False and ctx["model"]["held_picks"][0]["symbol"] == "NVDA"
    assert ctx["holdings"][0]["symbol"] == "NVDA" and ctx["vol_targets"]["moderate"] == 0.15
    assert "wrong asset class" in llm.calls[1]["messages"][-1].content
    changes = out["proposal"]["changes"]
    assert "Most holdings at once: 15 -> 10." in changes and any(c.startswith("Pause") for c in changes)
    assert out["proposal"]["payload"]["action"] == "pause"


def test_history_sent_to_llm_alternates_roles(client):
    h, uid = _signup(client)
    sid = _practice(uid)
    p = _say(client, h, "practice", sid, "stop loss 9%")["proposal"]
    client.post(f"/api/strategy-chat/proposals/{p['id']}/apply", headers=h)  # adds an "Applied" assistant row
    llm = FakeLLM({"reply": "ok", "change": None})
    cm, svc = _svc(uid, llm)
    try:
        svc.send("practice", sid, "thanks")
    finally:
        cm.__exit__(None, None, None)
    roles = [m.role for m in llm.calls[0]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert "Applied:" in llm.calls[0]["messages"][1].content


def test_router_uses_configured_llm(client, monkeypatch):
    h, uid = _signup(client)
    sid = _practice(uid)
    from central_trading.api.routers import strategy_chat as router_mod

    monkeypatch.setattr(router_mod, "get_llm", lambda: FakeLLM({"reply": "Holding steady.", "change": None}))
    out = _say(client, h, "practice", sid, "how's it going?")
    assert out["reply"] == "Holding steady." and out["proposal"] is None


def test_module_constants_are_consistent():
    assert set(sc.PRACTICE_ACTIONS) < set(sc.AUTO_ACTIONS)
    assert sc.fingerprint({"a": 1, "b": 2}) == sc.fingerprint({"b": 2, "a": 1})
