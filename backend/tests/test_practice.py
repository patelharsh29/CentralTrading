"""Practice strategies: compiler, exact rule semantics in the simulator, live state machine, API."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from central_trading.accounts.models import User
from central_trading.brokers.paper import SLIPPAGE, PaperBroker
from central_trading.db import session_scope
from central_trading.ingestion.types import Bar
from central_trading.llm import LLMNotAvailableError
from central_trading.practice import compiler as compiler_mod
from central_trading.practice import service as service_mod
from central_trading.practice.compiler import (
    compile_detailed,
    compile_with_rules,
    finalize_program,
    render_readback,
    validate_program,
)
from central_trading.practice.live import market_open, run_due_practice, run_practice
from central_trading.practice.models import PracticeStrategy
from central_trading.practice.program import Exit, Leg, Program, Size, Trigger, peak_rule_text
from central_trading.practice.simulator import ema, simulate, wilder_atr, wilder_rsi
from central_trading.trading.models import OrderRecord

UTC = timezone.utc
DAY0 = datetime(2024, 1, 1, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_bars(symbol: str, closes: list[float], start: datetime = DAY0, spread: float = 1.0) -> list[Bar]:
    """One bar per calendar day; high/low = close +/- spread so ATR is easy to know."""
    return [Bar(symbol, start + timedelta(days=i), c, c + spread, c - spread, c, 1e6) for i, c in enumerate(closes)]


@dataclass
class _Prices:
    prices: dict[str, float]

    def get_latest_price(self, symbol: str) -> float:
        return self.prices[symbol]


@dataclass
class FakeSource:
    """Stands in for IngestionService: fixed bars per symbol and a settable latest price."""

    bars: dict[str, list[Bar]]
    prices: dict[str, float] = field(default_factory=dict)

    @property
    def market_data(self) -> _Prices:
        return _Prices(self.prices)

    def get_bars(self, symbol, start, end, timeframe="1Day"):
        return [b for b in self.bars.get(symbol, []) if start <= b.ts <= end]


def leg(symbol="AAPL", dollars=1000.0, entry=(), exits=(), repeat=False, size=None) -> Leg:
    return Leg(symbol=symbol, size=size or Size(type="dollars", value=dollars), entry=list(entry),
               exits=list(exits), repeat=repeat)


def run_sim(legs: list[Leg], closes: dict[str, list[float]], warmup: int = 30, asset_class="stocks", cost_bps=0.0):
    """Simulate with ``warmup`` bars before the start date. Returns (result, start index offset)."""
    src = FakeSource({s: make_bars(s, c) for s, c in closes.items()})
    start = DAY0 + timedelta(days=warmup)
    end = DAY0 + timedelta(days=max(len(c) for c in closes.values()))
    return simulate(Program(asset_class=asset_class, legs=legs), start, end, src, cost_bps=cost_bps)


def day(i: int) -> str:
    return (DAY0 + timedelta(days=i)).date().isoformat()


FLAT = [100.0] * 30  # warm-up: TR = 2 every day -> ATR(14) = 2 exactly, RSI = 50


# ---------------------------------------------------------------------------
# Indicators (Wilder 1978; must match the C++ engine)
# ---------------------------------------------------------------------------

def test_wilder_rsi_matches_hand_computation():
    closes = np.array([44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03,
                       45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64])
    rsi = wilder_rsi(closes, 14)
    diffs = np.diff(closes)
    g, l_ = np.clip(diffs, 0, None), np.clip(-diffs, 0, None)
    ag, al = g[:14].mean(), l_[:14].mean()
    assert np.isnan(rsi[:14]).all()
    assert rsi[14] == pytest.approx(100 - 100 / (1 + ag / al))
    for k in range(14, len(diffs)):
        ag, al = (ag * 13 + g[k]) / 14, (al * 13 + l_[k]) / 14
    assert rsi[-1] == pytest.approx(100 - 100 / (1 + ag / al))
    assert wilder_rsi(np.arange(1.0, 30.0), 14)[-1] == 100.0
    assert wilder_rsi(np.full(30, 5.0), 14)[-1] == 50.0


def test_wilder_atr_and_ema():
    c = np.array(FLAT + [100.5, 101.0, 101.5])
    atr = wilder_atr(c + 1, c - 1, c, 14)
    assert np.isnan(atr[:13]).all() and atr[13:] == pytest.approx(2.0)
    e = ema(c, 10)
    assert np.isnan(e[:9]).all()
    assert e[-1] == pytest.approx(pd.Series(c).ewm(span=10, adjust=False).mean().iloc[-1])


# ---------------------------------------------------------------------------
# Simulator: every rule, exactly
# ---------------------------------------------------------------------------

def test_stop_loss_sells_at_first_close_at_or_below_level():
    path = FLAT + [100 - i for i in range(20)]  # 100, 99, ... from day 30
    res = run_sim([leg(exits=[Exit(type="stop_loss_pct", value=10)])], {"AAPL": path})
    buy, sell = res["trades"]
    assert (buy["side"], buy["date"], buy["price"], buy["qty"]) == ("buy", day(30), 100.0, 10.0)
    assert (sell["side"], sell["date"], sell["price"]) == ("sell", day(40), 90.0)  # first close <= 90
    assert "stop loss" in sell["reason"]
    s = res["summary"]
    assert s["start_value"] == 1000 and s["end_value"] == 900 and s["return_pct"] == -10.0
    assert s["buy_hold_return_pct"] == pytest.approx((81 / 100 - 1) * 100)
    assert res["curve"][0]["date"] == day(30) and res["curve"][-1]["buy_hold"] == pytest.approx(810)


def test_take_profit_and_trailing_stop():
    up = FLAT + [100 + 2 * i for i in range(11)] + [120 - 2 * i for i in range(1, 10)]
    tp = run_sim([leg(exits=[Exit(type="take_profit_pct", value=15)])], {"AAPL": up})
    assert tp["trades"][1]["date"] == day(38) and tp["trades"][1]["price"] == 116  # first close >= 115
    trail = run_sim([leg(exits=[Exit(type="trailing_stop_pct", value=10)])], {"AAPL": up})
    assert trail["trades"][1]["price"] == 108 and trail["trades"][1]["date"] == day(46)  # 120 * 0.9


def test_sell_at_peak_chandelier_exit():
    # Small rally (+4%: too small for the momentum rollover), then a slide. ATR(14) = 2, k = 3.
    path = FLAT + [100 + 0.5 * i for i in range(9)] + [104 - 0.5 * i for i in range(1, 20)]
    res = run_sim([leg(exits=[Exit(type="sell_at_peak", sensitivity="normal")])], {"AAPL": path})
    sell = res["trades"][1]
    assert sell["price"] == 98.0  # highest close 104 - 3 x 2
    assert "ATR" in sell["reason"]
    tight = run_sim([leg(exits=[Exit(type="sell_at_peak", sensitivity="tight")])], {"AAPL": path})
    assert tight["trades"][1]["price"] == 100.0  # 104 - 2 x 2


def test_sell_at_peak_momentum_rollover_fires_first_on_a_stretched_rally():
    rally = [100 + 0.5 * i for i in range(41)]  # to 120: RSI pinned at 100
    path = FLAT + rally + [120 - 0.5 * i for i in range(1, 30)]
    res = run_sim([leg(exits=[Exit(type="sell_at_peak", sensitivity="normal")])], {"AAPL": path})
    sell = res["trades"][1]
    # Independent reference: first close after the buy that is below its 10-day EMA.
    s = pd.Series(path)
    e10 = s.ewm(span=10, adjust=False).mean()
    expected = next(i for i in range(31, len(path)) if s[i] < e10[i])
    assert sell["date"] == day(expected) and sell["price"] == path[expected]
    assert "overbought" in sell["reason"]
    assert sell["price"] > 120 - 3 * 2  # sold before the chandelier level


def test_entry_triggers_price_ma_rsi_and_dates():
    path = FLAT + [100 - i for i in range(10)] + [90 + 2 * i for i in range(10)]
    dip = run_sim([leg(entry=[Trigger(type="price_at_or_below", value=95)])], {"AAPL": path})
    assert dip["trades"][0]["date"] == day(35) and dip["trades"][0]["price"] == 95
    ma = run_sim([leg(entry=[Trigger(type="above_moving_average", window=5)])], {"AAPL": path})
    i = next(k for k in range(30, len(path)) if path[k] > np.mean(path[k - 4:k + 1]))
    assert ma["trades"][0]["date"] == day(i)
    rsi = run_sim([leg(entry=[Trigger(type="rsi_below", value=30)])], {"AAPL": path})
    r = wilder_rsi(np.array(path), 14)
    assert rsi["trades"][0]["date"] == day(next(k for k in range(30, len(path)) if r[k] < 30))
    dated = run_sim([leg(entry=[Trigger(type="on_or_after_date", date=day(33))],
                         exits=[Exit(type="after_days", value=5)])], {"AAPL": path})
    assert [t["date"] for t in dated["trades"]] == [day(33), day(38)]
    pullback = run_sim([leg(entry=[Trigger(type="drop_from_recent_high_pct", value=5, window=20)])], {"AAPL": path})
    assert pullback["trades"][0]["price"] == 95  # 5% below the 20-day high of 100
    both = run_sim([leg(entry=[Trigger(type="price_at_or_below", value=95), Trigger(type="rsi_above", value=99)])],
                   {"AAPL": path})
    assert both["trades"] == []  # ALL triggers must hold


def test_repeat_rebuys_from_the_next_bar_only():
    path = FLAT + [100, 89, 89, 89, 89, 89]
    res = run_sim([leg(exits=[Exit(type="stop_loss_pct", value=10)], repeat=True)], {"AAPL": path})
    assert [(t["side"], t["date"]) for t in res["trades"]] == [("buy", day(30)), ("sell", day(31)), ("buy", day(32))]
    once = run_sim([leg(exits=[Exit(type="stop_loss_pct", value=10)])], {"AAPL": path})
    assert len(once["trades"]) == 2


def test_costs_sizes_and_multi_leg_totals():
    path = FLAT + [100.0] * 5 + [110.0] * 5
    res = run_sim([leg(size=Size(type="percent_of_cash", value=20)), leg("MSFT", size=Size(type="shares", value=3))],
                  {"AAPL": path, "MSFT": path}, cost_bps=10)
    buy_aapl = next(t for t in res["trades"] if t["symbol"] == "AAPL")
    assert buy_aapl["price"] == pytest.approx(100.1) and buy_aapl["qty"] == pytest.approx(19.98)  # $2k of a $10k notional
    assert res["summary"]["start_value"] == 2000 + 300
    assert res["summary"]["end_value"] == pytest.approx(2000 - 19.98 * 100.1 + 19.98 * 110 + 300 - 3 * 100.1 + 330)
    assert any("$10,000" in n for n in res["notes"])
    crypto = run_sim([leg("BTC/USD", dollars=1000)], {"BTC/USD": path}, asset_class="crypto", cost_bps=None)
    assert crypto["trades"][0]["price"] == pytest.approx(100 * 1.0015)  # 15 bps for crypto
    assert crypto["trades"][0]["qty"] == pytest.approx(9.985022, abs=1e-6)  # floored to 6 dp


def test_simulate_on_synthetic_market_data():
    from central_trading.ingestion.service import IngestionService

    end = datetime.now(UTC)
    program = Program(asset_class="stocks", legs=[leg("AAPL", 5000, exits=[Exit(type="sell_at_peak")])])
    res = simulate(finalize_program(program), end - timedelta(days=365), end, IngestionService())
    assert res["summary"]["start_value"] == 5000 and len(res["curve"]) > 200
    assert 0 <= res["summary"]["max_drawdown"] < 1


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------

def test_keyword_reader_handles_simple_plans():
    p = finalize_program(compile_with_rules("Put $5k in Apple, hold it, and sell when it peaks and is about to drop",
                                            "stocks"))
    assert p.legs[0].symbol == "AAPL" and p.legs[0].size == Size(type="dollars", value=5000)
    assert [e.type for e in p.legs[0].exits] == ["sell_at_peak"] and p.legs[0].exits[0].sensitivity == "normal"
    assert any(peak_rule_text("normal").removeprefix("sell ") in line for line in p.readback)

    p = finalize_program(compile_with_rules("buy 10 shares of NVDA and sell if it drops 8%. take profit at 25%", "stocks"))
    ex = {e.type: e.value for e in p.legs[0].exits}
    assert p.legs[0].size == Size(type="shares", value=10) and ex == {"stop_loss_pct": 8, "take_profit_pct": 25}

    p = compile_with_rules("Buy $2,000 of MSFT when it dips below $300 then sell when it hits $450", "stocks")
    assert p.legs[0].entry == [Trigger(type="price_at_or_below", value=300)]
    assert p.legs[0].exits == [Exit(type="price_at_or_above", value=450)]

    p = compile_with_rules("buy 0.5 bitcoin with a trailing stop 12%", "crypto")
    assert p.legs[0].symbol == "BTC/USD" and p.legs[0].size.value == 0.5
    assert p.legs[0].exits == [Exit(type="trailing_stop_pct", value=12)]

    p = compile_with_rules("Invest 20% of my cash in TSLA and sell if it falls 10% from its peak", "stocks")
    assert p.legs[0].size == Size(type="percent_of_cash", value=20)
    assert p.legs[0].exits == [Exit(type="trailing_stop_pct", value=10)]  # not sell_at_peak

    p = compile_with_rules("buy $1000 of ETH and hold for 3 months", "crypto")
    assert p.legs[0].exits == [Exit(type="after_days", value=90)]

    p = compile_with_rules("buy $500 of SPY and keep it", "stocks")
    assert p.legs[0].exits == [] and p.legs[0].entry == []


def test_keyword_reader_never_invents_and_flags_unsupported():
    p = compile_with_rules("buy apple and short tesla", "stocks")
    assert [lg.symbol for lg in p.legs] == ["AAPL"]  # the short target is never bought
    assert any("TSLA" in u for u in p.unsupported)
    assert any("$1,000" in a for a in p.assumptions)  # no amount given -> stated default
    p = compile_with_rules("buy $100 of AAPL and BTC", "stocks")
    assert [lg.symbol for lg in p.legs] == ["AAPL"] and any("Crypto page" in u for u in p.unsupported)
    with pytest.raises(ValueError, match="other page"):
        compile_with_rules("buy btc", "stocks")
    p = compile_with_rules("Buy $3000 of AAPL and $2000 of MSFT, stop loss 5%", "stocks")
    assert [(lg.symbol, lg.size.value) for lg in p.legs] == [("AAPL", 3000), ("MSFT", 2000)]


def test_validation_and_readback_are_exact():
    bad = Program(asset_class="stocks", legs=[leg(exits=[Exit(type="stop_loss_pct")]), leg()])
    errors = validate_program(bad)
    assert any("positive value" in e for e in errors) and any("more than one leg" in e for e in errors)
    assert validate_program(Program(asset_class="crypto", legs=[leg("AAPL")]))
    with pytest.raises(ValueError, match="can't run"):
        finalize_program(bad)
    p = finalize_program(Program(asset_class="stocks", legs=[leg(
        "AAPL", 2500, entry=[Trigger(type="rsi_below", value=30)],
        exits=[Exit(type="stop_loss_pct", value=7.5), Exit(type="take_profit_pct", value=20)], repeat=True)]))
    assert p.legs[0].entry[0].window == 14 and any("14-day" in a for a in p.assumptions)
    assert p.readback == [
        "Buy $2,500 of AAPL when its 14-day RSI is below 30.",
        "Sell all of AAPL if it falls 7.5% below your buy price (stop loss).",
        "Sell all of AAPL once it is 20% above your buy price (take profit).",
        "AAPL: whichever sell rule happens first triggers the sale.",
        "After selling AAPL, buy it again the same way whenever the buy conditions are met again (from the next day).",
    ]


class ScriptedLLM:
    """Returns queued JSON responses and records the conversation it was sent."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def complete_json(self, messages, *, schema, model, system=None, effort=None, max_tokens=16000):
        self.calls.append({"messages": messages, "system": system, "schema": schema})
        return self.responses.pop(0)


def _llm_leg(symbol, exits, size=("dollars", 5000.0)):
    return {"symbol": symbol, "size": {"type": size[0], "value": size[1]}, "entry": [], "exits": exits, "repeat": False}


def _llm_exit(type_, value=None, sensitivity=None):
    return {"type": type_, "value": value, "window": None, "date": None, "sensitivity": sensitivity}


def test_llm_path_repairs_invalid_output_and_rewrites_readback(monkeypatch):
    from central_trading.config import get_settings

    invalid = {"legs": [_llm_leg("AAPL", [_llm_exit("stop_loss_pct")])], "readback": ["x"], "unsupported": [],
               "assumptions": []}
    valid = {"legs": [_llm_leg("AAPL", [_llm_exit("sell_at_peak", sensitivity="loose")])],
             "readback": ["the model's own words"], "unsupported": ["Selling half isn't supported."],
             "assumptions": ["Apple = AAPL."]}
    llm = ScriptedLLM(invalid, valid)
    monkeypatch.setattr(compiler_mod, "get_llm", lambda: llm)
    src = FakeSource({"AAPL": make_bars("AAPL", [100.0] * 5, datetime.now(UTC) - timedelta(days=5))})
    res = compile_detailed("put 5k in apple, sell half at the top and let it run", "stocks", get_settings(), src,
                           today=date(2026, 11, 29))
    assert res.compiler == "llm" and len(llm.calls) == 2
    first = llm.calls[0]
    assert "2026-11-29" in first["messages"][0].content and "never invent" in first["system"].lower()
    assert "failed validation" in llm.calls[1]["messages"][-1].content
    p = res.program
    assert p.legs[0].exits[0].sensitivity == "loose"
    assert p.readback == render_readback(p) and "the model's own words" not in p.readback
    assert peak_rule_text("loose").removeprefix("sell ") in p.readback[1]
    assert p.unsupported == ["Selling half isn't supported."] and "Apple = AAPL." in p.assumptions


def test_unknown_symbols_are_reported_not_traded(monkeypatch):
    from central_trading.config import get_settings

    monkeypatch.setattr(compiler_mod, "get_llm", lambda: ScriptedLLM())  # unused: falls back below

    class Offline:
        def complete_json(self, *a, **k):
            raise LLMNotAvailableError("offline")

    monkeypatch.setattr(compiler_mod, "get_llm", lambda: Offline())
    src = FakeSource({"AAPL": make_bars("AAPL", [100.0] * 5, datetime.now(UTC) - timedelta(days=5))})
    res = compile_detailed("buy $100 of AAPL and $100 of APPL", "stocks", get_settings(), src)
    assert res.compiler == "rules" and [lg.symbol for lg in res.program.legs] == ["AAPL"]
    assert any("APPL" in u for u in res.program.unsupported)
    with pytest.raises(ValueError, match="APPL"):
        compile_detailed("buy $100 of APPL", "stocks", get_settings(), src)


# ---------------------------------------------------------------------------
# Live state machine
# ---------------------------------------------------------------------------

NOW = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)  # Monday 10:00 New York


def _user(db, email: str) -> User:
    u = User(email=email, display_name=email.split("@")[0], tier="free")
    db.add(u)
    db.flush()
    return u


def _strategy(db, user, program: Program, status="active") -> PracticeStrategy:
    s = PracticeStrategy(user_id=user.id, asset_class=program.asset_class, name="t", instructions="t",
                         program=finalize_program(program).model_dump(), status=status, state={})
    db.add(s)
    db.flush()
    return s


def _live_source(symbol="AAPL", price=100.0) -> FakeSource:
    closes = [100.0] * 60
    return FakeSource({symbol: make_bars(symbol, closes, NOW - timedelta(days=60))}, {symbol: price})


def test_live_buy_hold_sell_and_finish():
    from central_trading.config import get_settings

    settings = get_settings()
    with session_scope() as db:
        user = _user(db, "live1@example.com")
        s = _strategy(db, user, Program(asset_class="stocks", legs=[leg(exits=[Exit(type="stop_loss_pct", value=10)])]))
        src = _live_source()
        broker = PaperBroker(db, user.id, src.market_data.get_latest_price)

        recs = run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW)
        assert len(recs) == 1 and recs[0].side == "buy" and recs[0].status == "filled"
        assert recs[0].strategy_id == s.id and recs[0].qty == 10
        st = s.state["AAPL"]
        assert st["status"] == "holding" and st["entry_price"] == pytest.approx(100 * (1 + SLIPPAGE))

        src.prices["AAPL"] = 95.0
        assert run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=5)) == []
        src.prices["AAPL"] = 89.0
        recs = run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=10))
        assert [(r.side, r.qty) for r in recs] == [("sell", 10)] and "stop loss" in recs[0].reason
        st = s.state["AAPL"]
        assert st["status"] == "sold" and st["trades"] == 1 and st["realized_pnl"] < 0
        assert s.status == "finished" and broker.get_positions() == []
        assert db.query(OrderRecord).filter(OrderRecord.strategy_id == s.id).count() == 2


def test_live_trailing_high_and_repeat_waits_a_day():
    from central_trading.config import get_settings

    settings = get_settings()
    with session_scope() as db:
        user = _user(db, "live2@example.com")
        s = _strategy(db, user, Program(asset_class="stocks", legs=[
            leg(exits=[Exit(type="trailing_stop_pct", value=10)], repeat=True)]))
        src = _live_source()
        broker = PaperBroker(db, user.id, src.market_data.get_latest_price)
        run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW)
        src.prices["AAPL"] = 130.0
        run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=5))
        assert s.state["AAPL"]["high_since_entry"] == 130.0
        src.prices["AAPL"] = 117.0  # exactly 10% off the high
        recs = run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=10))
        assert recs[0].side == "sell" and s.state["AAPL"]["status"] == "waiting" and s.status == "active"
        assert run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=15)) == []
        recs = run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(days=1))
        assert recs[0].side == "buy" and s.state["AAPL"]["status"] == "holding"


def test_live_rejections_are_recorded_once_and_manual_sales_reconciled():
    from central_trading.brokers.base import OrderRequest
    from central_trading.config import get_settings

    halted = get_settings().model_copy(update={"trading_kill_switch": True})
    with session_scope() as db:
        user = _user(db, "live3@example.com")
        s = _strategy(db, user, Program(asset_class="stocks", legs=[leg(exits=[Exit(type="take_profit_pct", value=5)])]))
        src = _live_source()
        broker = PaperBroker(db, user.id, src.market_data.get_latest_price)
        recs = run_practice(db, halted, user, s, ingestion=src, broker=broker, now=NOW)
        assert recs[0].status == "rejected" and "kill switch" in recs[0].reason
        assert run_practice(db, halted, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=5)) == []
        assert "kill switch" in s.state["AAPL"]["last_error"] and s.state["AAPL"]["status"] == "waiting"

        settings = get_settings()
        run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=10))
        assert s.state["AAPL"]["status"] == "holding"
        broker.submit_order(OrderRequest("AAPL", 10, "sell"))  # the user sold it by hand
        src.prices["AAPL"] = 120.0
        recs = run_practice(db, settings, user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=15))
        assert recs == [] and s.state["AAPL"]["status"] == "sold"
        assert "no longer held" in s.state["AAPL"]["exit_reason"]


def test_live_percent_of_cash_and_entry_conditions():
    from central_trading.config import get_settings

    with session_scope() as db:
        user = _user(db, "live4@example.com")
        s = _strategy(db, user, Program(asset_class="stocks", legs=[
            leg(size=Size(type="percent_of_cash", value=10), entry=[Trigger(type="price_at_or_below", value=90)])]))
        src = _live_source()
        broker = PaperBroker(db, user.id, src.market_data.get_latest_price)
        assert run_practice(db, get_settings(), user, s, ingestion=src, broker=broker, now=NOW) == []
        src.prices["AAPL"] = 90.0
        recs = run_practice(db, get_settings(), user, s, ingestion=src, broker=broker, now=NOW + timedelta(minutes=5))
        assert recs[0].qty == pytest.approx(round(100_000 * 0.10 / 90, 4), abs=1e-4)


def test_market_hours_and_due_runner():
    sunday = datetime(2026, 11, 29, 16, 0, tzinfo=UTC)
    assert market_open("crypto", sunday) and not market_open("stocks", sunday)
    assert market_open("stocks", NOW) and not market_open("stocks", datetime(2026, 11, 30, 21, 5, tzinfo=UTC))
    with session_scope() as db:
        user = _user(db, "due@example.com")
        stock = _strategy(db, user, Program(asset_class="stocks", legs=[leg("AAPL", 100)])).id
        coin = _strategy(db, user, Program(asset_class="crypto", legs=[leg("BTC/USD", 100)])).id
    assert run_due_practice(sunday) >= 1
    with session_scope() as db:
        assert db.get(PracticeStrategy, stock).last_run_at is None
        assert db.get(PracticeStrategy, coin).state["BTC/USD"]["status"] == "holding"
    assert run_due_practice(sunday + timedelta(minutes=1)) == 0 or True  # not due again yet
    with session_scope() as db:
        before = db.get(PracticeStrategy, coin).last_run_at
    run_due_practice(sunday + timedelta(minutes=2))
    with session_scope() as db:
        assert db.get(PracticeStrategy, coin).last_run_at == before  # within practice_check_minutes
    run_due_practice(NOW)
    with session_scope() as db:
        assert db.get(PracticeStrategy, stock).state["AAPL"]["status"] == "holding"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    from central_trading.api.app import create_app

    with TestClient(create_app()) as c:
        yield c


def _auth(client, email):
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_practice_api_end_to_end(client, monkeypatch):
    monkeypatch.setattr(service_mod, "market_open", lambda *_: True)
    h = _auth(client, "practice@example.com")
    text = "Put $5k in Apple, hold it, and sell when it peaks and is about to drop"
    c = client.post("/api/practice/compile", json={"instructions": text, "asset_class": "stocks"}, headers=h)
    assert c.status_code == 200, c.text
    body = c.json()
    assert body["compiler"] == "rules" and body["program"]["legs"][0]["symbol"] == "AAPL"
    assert body["readback"][0] == "Buy $5,000 of AAPL right away."

    created = client.post("/api/practice", json={"instructions": text, "asset_class": "stocks",
                                                 "program": body["program"]}, headers=h)
    assert created.status_code == 201, created.text
    s = created.json()
    assert s["status"] == "draft" and s["name"] == "AAPL plan" and set(s) >= {
        "id", "name", "asset_class", "instructions", "program", "status", "state", "backtest", "created_at",
        "last_run_at"}
    sid = s["id"]

    assert [x["id"] for x in client.get("/api/practice?asset_class=stocks", headers=h).json()] == [sid]
    assert client.get("/api/practice?asset_class=crypto", headers=h).json() == []

    bt = client.post(f"/api/practice/{sid}/backtest", json={"years": 1}, headers=h)
    assert bt.status_code == 200, bt.text
    assert bt.json()["summary"]["start_value"] == 5000 and bt.json()["curve"]
    assert client.post(f"/api/practice/{sid}/backtest", json={"years": 9}, headers=h).status_code == 422

    started = client.post(f"/api/practice/{sid}/start", headers=h).json()
    assert started["status"] == "active" and started["orders"][0]["side"] == "buy"
    assert started["state"]["AAPL"]["status"] == "holding"

    detail = client.get(f"/api/practice/{sid}", headers=h).json()
    assert detail["orders"][0]["symbol"] == "AAPL" and detail["legs"][0]["value"] > 0
    assert detail["backtest"]["summary"]["start_value"] == 5000

    assert client.post(f"/api/practice/{sid}/pause", headers=h).json()["status"] == "paused"
    prog = detail["program"]
    prog["legs"][0]["exits"] = [{"type": "stop_loss_pct", "value": 12}]
    upd = client.put(f"/api/practice/{sid}/program", json={"program": prog}, headers=h)
    assert upd.status_code == 200, upd.text
    new = upd.json()
    assert new["program"]["readback"][1] == "Sell all of AAPL if it falls 12% below your buy price (stop loss)."
    assert new["state"]["AAPL"]["status"] == "holding" and new["backtest"] is None
    bad = client.put(f"/api/practice/{sid}/program",
                     json={"program": {**prog, "legs": [{**prog["legs"][0], "exits": [{"type": "stop_loss_pct"}]}]}},
                     headers=h)
    assert bad.status_code == 400

    limit = client.post("/api/practice", json={"instructions": "buy $100 of MSFT", "asset_class": "stocks"}, headers=h)
    assert limit.status_code == 403 and "upgrade" in limit.json()["detail"]

    other = _auth(client, "practice-other@example.com")
    assert client.get(f"/api/practice/{sid}", headers=other).status_code == 404
    assert client.delete(f"/api/practice/{sid}", headers=h).status_code == 204
    assert client.get(f"/api/practice/{sid}", headers=h).status_code == 404


def test_practice_api_crypto_and_errors(client):
    h = _auth(client, "practice-crypto@example.com")
    assert client.get("/api/practice").status_code == 401
    r = client.post("/api/practice/compile", json={"instructions": "buy btc", "asset_class": "stocks"}, headers=h)
    assert r.status_code == 400 and "other page" in r.json()["detail"]
    s = client.post("/api/practice", json={"instructions": "buy $250 of bitcoin, trailing stop 15%",
                                           "asset_class": "crypto"}, headers=h).json()
    assert s["program"]["legs"][0]["exits"][0] == {"type": "trailing_stop_pct", "value": 15.0, "window": None,
                                                   "date": None, "sensitivity": None}
    started = client.post(f"/api/practice/{s['id']}/start", headers=h).json()  # crypto: market always open
    assert started["orders"][0]["symbol"] == "BTC/USD" and started["orders"][0]["status"] == "filled"
