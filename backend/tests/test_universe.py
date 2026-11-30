"""Universe & market scanner: asset lists, snapshots, bulk bars, charts, Markets API.

Everything runs offline: Alpaca is replaced by ``httpx.MockTransport``
handlers and the default provider is ``SyntheticMarketData`` (conftest).
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, update

from central_trading.config import Settings
from central_trading.db import session_scope
from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ingestion.types import Bar
from central_trading.universe.assets import (
    AlpacaAssetsClient,
    AssetRepository,
    parse_alpaca_asset,
    synthetic_assets,
)
from central_trading.universe.models import Asset
from central_trading.universe.service import UniverseCache, UniverseService, _bridge
from central_trading.universe.snapshots import (
    SNAPSHOT_BATCH,
    AlpacaSnapshotsClient,
    parse_snapshot,
    snapshot_from_bars,
)

NOW = datetime.now(timezone.utc)
ALPACA = Settings(market_data_provider="alpaca", alpaca_api_key="k", alpaca_api_secret="s", alpaca_data_feed="sip")


def _no_sleep(_seconds: float) -> None:
    return None


# ---------------------------------------------------------------------------
# A fake Alpaca: assets on the trading host, snapshots + bars on the data host
# ---------------------------------------------------------------------------
class FakeAlpaca:
    """Routes requests like Alpaca would, and records every call."""

    def __init__(self, stocks: list[dict] | None = None, crypto: list[dict] | None = None,
                 snaps: dict[str, dict] | None = None, bars: dict[str, list[dict]] | None = None,
                 reject: set[str] | None = None, fail_bars_for: set[str] | None = None) -> None:
        self.stocks = stocks or []
        self.crypto = crypto or []
        self.snaps = snaps or {}
        self.bars = bars or {}
        self.reject = reject or set()  # symbols that make a request 400 (like a malformed ticker)
        self.fail_bars_for = fail_bars_for or set()  # symbols whose bars batch 500s
        self.calls: list[httpx.Request] = []
        self.page_size = 3

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        assert request.headers["APCA-API-KEY-ID"] == "k"
        path, params = request.url.path, request.url.params
        if path == "/v2/assets":
            assert params["status"] == "active"
            return httpx.Response(200, json=self.stocks if params["asset_class"] == "us_equity" else self.crypto)
        symbols = params.get("symbols", "").split(",")
        if any(s in self.reject for s in symbols):
            return httpx.Response(400, json={"message": "invalid symbol"})
        if path in ("/v2/stocks/snapshots", "/v1beta3/crypto/us/snapshots"):
            body = {s: self.snaps.get(s) for s in symbols if s in self.snaps}
            return httpx.Response(200, json={"snapshots": body} if "crypto" in path else body)
        if path in ("/v2/stocks/bars", "/v1beta3/crypto/us/bars"):
            if any(s in self.fail_bars_for for s in symbols):
                return httpx.Response(500, text="boom")
            if path == "/v2/stocks/bars":
                assert params["adjustment"] == "all" and params["timeframe"] == "1Day"
            start = datetime.fromisoformat(params["start"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(params["end"].replace("Z", "+00:00"))
            flat = [(s, b) for s in symbols for b in self.bars.get(s, []) if _in_range(b, start, end)]
            offset = int(params.get("page_token") or 0)
            page = flat[offset:offset + self.page_size]
            grouped: dict[str, list[dict]] = {}
            for s, b in page:
                grouped.setdefault(s, []).append(b)
            nxt = str(offset + self.page_size) if offset + self.page_size < len(flat) else None
            return httpx.Response(200, json={"bars": grouped, "next_page_token": nxt})
        return httpx.Response(404, json={"message": f"no route {path}"})

    def client(self, base: str) -> httpx.Client:
        return httpx.Client(base_url=base, transport=httpx.MockTransport(self.handler))

    def service(self, cache: UniverseCache | None = None, **kwargs) -> UniverseService:
        return UniverseService(
            ALPACA,
            assets_client=AlpacaAssetsClient(ALPACA, client=self.client("https://trade.test")),
            data_client=AlpacaSnapshotsClient(ALPACA, client=self.client("https://data.test"), sleep=_no_sleep),
            cache=cache or UniverseCache(),
            **kwargs,
        )

    def count(self, path: str) -> int:
        return sum(1 for c in self.calls if c.url.path == path)


def _in_range(bar: dict, start: datetime, end: datetime) -> bool:
    try:
        return start <= datetime.fromisoformat(bar["t"].replace("Z", "+00:00")) <= end
    except ValueError:
        return True  # malformed rows are passed through for the client to reject


def _asset(symbol: str, name: str = "", **kw) -> dict:
    return {"symbol": symbol, "name": name or symbol, "exchange": kw.pop("exchange", "NASDAQ"), "tradable": True,
            "fractionable": True, "shortable": True, "attributes": kw.pop("attributes", []), **kw}


def _snap(price: float, prev: float, volume: float, vwap: float | None = None, prev_volume: float | None = None) -> dict:
    return {
        "latestTrade": {"p": price},
        "dailyBar": {"o": prev, "h": price, "l": prev, "c": price, "v": volume, "vw": vwap or price},
        "prevDailyBar": {"c": prev, "v": volume if prev_volume is None else prev_volume, "vw": prev},
    }


def _daily(day: datetime, close: float) -> dict:
    return {"t": day.strftime("%Y-%m-%dT05:00:00Z"), "o": close, "h": close * 1.01, "l": close * 0.99, "c": close,
            "v": 1000}


# ---------------------------------------------------------------------------
# Asset parsing and the asset table
# ---------------------------------------------------------------------------
def test_parse_alpaca_asset_filters_untradable_and_odd_rows():
    ok = parse_alpaca_asset(_asset("AAPL", "Apple Inc.", attributes=["has_options", "fractional_eh_enabled"]), "stocks")
    assert ok is not None and ok.options_enabled and ok.fractionable and ok.name == "Apple Inc."
    assert parse_alpaca_asset(_asset("NOPT"), "stocks").options_enabled is False
    assert parse_alpaca_asset({**_asset("HALT"), "tradable": False}, "stocks") is None
    assert parse_alpaca_asset(_asset("PINK", exchange="OTC"), "stocks") is None
    assert parse_alpaca_asset({"name": "no symbol", "tradable": True}, "stocks") is None
    assert parse_alpaca_asset("garbage", "stocks") is None  # type: ignore[arg-type]
    # Crypto: only USD-quoted, never stablecoins, never optionable.
    btc = parse_alpaca_asset(_asset("BTC/USD", "Bitcoin", exchange="CRYPTO"), "crypto")
    assert btc is not None and btc.asset_class == "crypto" and not btc.options_enabled
    assert parse_alpaca_asset(_asset("ETH/BTC", exchange="CRYPTO"), "crypto") is None
    assert parse_alpaca_asset(_asset("USDT/USD", exchange="CRYPTO"), "crypto") is None


def test_synthetic_universe_is_real_tickers():
    stocks, crypto = synthetic_assets("stocks"), synthetic_assets("crypto")
    assert 75 <= len(stocks) <= 90 and len(crypto) == 15
    symbols = {a.symbol for a in stocks}
    assert {"AAPL", "MSFT", "SPY", "NVDA", "JPM", "XOM"} <= symbols
    assert len(symbols) == len(stocks)  # no duplicates
    assert all("/" in a.symbol and a.symbol.endswith("/USD") for a in crypto)


def test_refresh_assets_stores_and_retires_delisted_symbols():
    fake = FakeAlpaca(stocks=[_asset("UVAA", attributes=["has_options"]), _asset("UVAB"),
                              _asset("UVAC", exchange="OTC")])
    svc = fake.service()
    assert svc.refresh_assets("stocks") == 2
    listed = {a["symbol"]: a for a in svc.assets("stocks")}
    assert {"UVAA", "UVAB"} <= set(listed) and "UVAC" not in listed
    assert listed["UVAA"]["options_enabled"] and not listed["UVAB"]["options_enabled"]

    fake.stocks = [_asset("UVAA", attributes=["has_options"])]  # UVAB delisted
    svc.refresh_assets("stocks")
    svc.cache.clear()
    listed = {a["symbol"] for a in svc.assets("stocks")}
    assert "UVAA" in listed and "UVAB" not in listed
    with session_scope() as s:
        assert s.get(Asset, "UVAB").tradable is False  # kept for history, but never bought

    fake.stocks = []
    with pytest.raises(Exception, match="no tradable"):
        svc.refresh_assets("stocks")  # an empty response must not wipe the market


def test_assets_refresh_daily_and_survive_outages():
    fake = FakeAlpaca(crypto=[_asset("UVX/USD", "Uvx Coin", exchange="CRYPTO")])
    svc = fake.service()
    svc.refresh_assets("crypto")
    svc.cache.clear()
    before = fake.count("/v2/assets")
    assert "UVX/USD" in {a["symbol"] for a in svc.assets("crypto")}
    assert fake.count("/v2/assets") == before  # fresh: served from the table

    with session_scope() as s:  # make the stored list two days old
        s.execute(update(Asset).where(Asset.asset_class == "crypto")
                  .values(updated_at=NOW - timedelta(days=2)))
    svc.cache.clear()
    svc.assets("crypto")
    assert fake.count("/v2/assets") == before + 1  # stale: refreshed once

    with session_scope() as s:
        s.execute(update(Asset).where(Asset.asset_class == "crypto")
                  .values(updated_at=NOW - timedelta(days=2)))
    broken = UniverseService(
        ALPACA,
        assets_client=AlpacaAssetsClient(ALPACA, client=httpx.Client(
            base_url="https://trade.test", transport=httpx.MockTransport(lambda r: httpx.Response(503)))),
        data_client=fake.service().data_client, cache=UniverseCache(),
    )
    assert "UVX/USD" in {a["symbol"] for a in broken.assets("crypto")}  # yesterday's list beats no list


def test_asset_repository_roundtrip():
    with session_scope() as s:
        repo = AssetRepository(s)
        repo.replace_class("stocks", synthetic_assets("stocks"))
        assert repo.last_refreshed("stocks") is not None
        assert {"AAPL", "SPY"} <= {a.symbol for a in repo.load_class("stocks")}


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------
def test_parse_snapshot_fields_and_fallbacks():
    row = parse_snapshot(_snap(110.0, 100.0, 1_000, vwap=105.0, prev_volume=3_000))
    assert row["price"] == 110.0 and row["prev_close"] == 100.0
    assert row["change_pct"] == pytest.approx(10.0)  # percent, not a fraction
    assert row["dollar_volume"] == pytest.approx(105_000)  # volume x VWAP
    assert row["avg_dollar_volume"] == pytest.approx((105_000 + 300_000) / 2)
    # No last trade -> daily close; no previous bar -> unknown change.
    row = parse_snapshot({"dailyBar": {"c": 50, "v": 10}})
    assert row["price"] == 50 and row["change_pct"] is None and row["prev_close"] is None
    assert parse_snapshot(None) is None
    assert parse_snapshot({"latestTrade": {"p": 0}}) is None
    assert parse_snapshot({"latestTrade": {"p": "nan"}, "dailyBar": None}) is None


def test_snapshot_from_bars_matches_last_two_closes():
    bars = SyntheticMarketData().get_bars("SNAPX", NOW - timedelta(days=10), NOW)
    row = snapshot_from_bars(bars)
    assert row["price"] == bars[-1].close and row["prev_close"] == bars[-2].close
    assert row["change_pct"] == pytest.approx((bars[-1].close / bars[-2].close - 1) * 100, abs=1e-3)
    assert snapshot_from_bars([]) is None


def test_snapshots_are_batched_bisected_and_retried():
    symbols = [f"S{i:03d}" for i in range(450)]
    fake = FakeAlpaca(snaps={s: _snap(10 + i, 10, 100) for i, s in enumerate(symbols)}, reject={"S137"})
    client = AlpacaSnapshotsClient(ALPACA, client=fake.client("https://data.test"), sleep=_no_sleep)
    out = client.snapshots("stocks", symbols)
    assert len(out) == 449 and "S137" not in out  # one bad symbol costs only itself
    sizes = [len(c.url.params["symbols"].split(",")) for c in fake.calls]
    assert sizes.count(SNAPSHOT_BATCH) == 2 and max(sizes) == SNAPSHOT_BATCH  # 450 = 200 + 200 + 50
    assert len(sizes) < 3 + 2 * 8  # bisection is logarithmic, not one request per symbol
    assert all(c.url.params["feed"] == "sip" for c in fake.calls)

    # 429 then success: retried, not dropped.
    attempts = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"AAA": _snap(5, 4, 10), "BBB": None})

    slept: list[float] = []
    c2 = AlpacaSnapshotsClient(ALPACA, client=httpx.Client(base_url="https://d", transport=httpx.MockTransport(flaky)),
                               sleep=slept.append)
    assert set(c2.snapshots("stocks", ["AAA", "BBB"])) == {"AAA"}  # null snapshot skipped
    assert attempts["n"] == 2 and slept == [1.0]


def test_sip_403_falls_back_to_iex_and_crypto_wrapper_is_unwrapped():
    feeds: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1beta3"):
            assert "feed" not in request.url.params
            return httpx.Response(200, json={"snapshots": {"BTC/USD": _snap(60_000, 59_000, 5)}})
        feeds.append(request.url.params["feed"])
        if request.url.params["feed"] == "sip":
            return httpx.Response(403, json={"message": "subscription does not permit querying recent SIP data"})
        return httpx.Response(200, json={"AAPL": _snap(200, 198, 1_000)})

    client = AlpacaSnapshotsClient(ALPACA, client=httpx.Client(base_url="https://d", transport=httpx.MockTransport(handler)),
                                   sleep=_no_sleep)
    assert "AAPL" in client.snapshots("stocks", ["AAPL"])
    assert feeds == ["sip", "iex"] and client.feed == "iex"
    assert parse_snapshot(client.snapshots("crypto", ["BTC/USD"])["BTC/USD"])["price"] == 60_000


def test_all_batches_failing_is_an_error_not_an_empty_market():
    client = AlpacaSnapshotsClient(ALPACA, client=httpx.Client(
        base_url="https://d", transport=httpx.MockTransport(lambda r: httpx.Response(500))), sleep=_no_sleep)
    with pytest.raises(Exception, match="All snapshot requests failed"):
        client.snapshots("stocks", ["AAA"])


def test_multi_symbol_bars_paginate_and_skip_malformed_rows():
    day = datetime(2024, 3, 1, tzinfo=timezone.utc)
    bars = {"AAA": [_daily(day + timedelta(days=i), 10 + i) for i in range(4)],
            "BBB": [_daily(day + timedelta(days=i), 20 + i) for i in range(3)] + [{"t": "bad"}]}
    fake = FakeAlpaca(bars=bars)
    client = AlpacaSnapshotsClient(ALPACA, client=fake.client("https://d"), sleep=_no_sleep)
    out = client.bars("stocks", ["AAA", "BBB", "NONE"], day - timedelta(days=1), day + timedelta(days=10))
    assert [b.close for b in out["AAA"]] == [10, 11, 12, 13]
    assert [b.close for b in out["BBB"]] == [20, 21, 22]
    assert out["NONE"] == []  # asked and answered: no data
    assert len(fake.calls) == 3  # 8 rows / 3 per page
    assert all(b.ts.tzinfo is not None for b in out["AAA"])


# ---------------------------------------------------------------------------
# Scan + liquidity
# ---------------------------------------------------------------------------
def _scan_fake() -> FakeAlpaca:
    return FakeAlpaca(
        stocks=[_asset("UVLIQ", "Liquid Co", attributes=["has_options"]), _asset("UVMID", "Mid Co"),
                _asset("UVPENNY", "Penny Co"), _asset("UVNOQ", "No Quote Co")],
        crypto=[_asset("UVBIG/USD", "Big Coin", exchange="CRYPTO"), _asset("UVCHEAP/USD", "Cheap Coin", exchange="CRYPTO")],
        snaps={
            "UVLIQ": _snap(100, 98, 2_000_000), "UVMID": _snap(50, 51, 100_000),
            "UVPENNY": _snap(2, 2.2, 90_000_000),  # huge volume but under $5
            "UVBIG/USD": _snap(1_000, 990, 1_000), "UVCHEAP/USD": _snap(0.2, 0.21, 50_000_000),
        },
    )


def test_scan_covers_every_tradable_asset_and_caches():
    fake = _scan_fake()
    svc = fake.service()
    svc.refresh_assets("stocks")
    rows = svc.scan("stocks")
    by = {r["symbol"]: r for r in rows}
    assert {"UVLIQ", "UVMID", "UVPENNY"} <= set(by) and "UVNOQ" not in by  # unpriceable rows skipped
    assert set(rows[0]) >= {"symbol", "name", "exchange", "price", "change_pct", "volume", "dollar_volume",
                            "prev_close", "options_enabled"}
    assert by["UVLIQ"]["options_enabled"] and by["UVLIQ"]["change_pct"] == pytest.approx(100 / 98 * 100 - 100, abs=1e-3)
    dvs = [r["dollar_volume"] for r in rows]
    assert dvs == sorted(dvs, reverse=True)

    calls = fake.count("/v2/stocks/snapshots")
    rows[0]["price"] = -1  # callers can't corrupt the cache
    again = svc.scan("stocks")
    assert fake.count("/v2/stocks/snapshots") == calls and min(r["price"] for r in again) > 0
    svc.scan("stocks", max_age_seconds=0)
    assert fake.count("/v2/stocks/snapshots") > calls


def test_liquid_symbols_price_floor_options_and_crypto():
    fake = _scan_fake()
    svc = fake.service()
    svc.refresh_assets("stocks")
    svc.refresh_assets("crypto")
    stocks = svc.liquid_symbols("stocks", 10)
    assert "UVPENNY" not in stocks  # sub-$5 excluded however much it trades
    assert stocks.index("UVLIQ") < stocks.index("UVMID")  # ranked by dollar volume
    assert svc.liquid_symbols("stocks", 10, require_options=True) == ["UVLIQ"]
    assert "UVPENNY" in svc.liquid_symbols("stocks", 10, min_price=1.0)
    assert svc.liquid_symbols("stocks", 1) == ["UVLIQ"]
    crypto = svc.liquid_symbols("crypto", 10)
    assert crypto[:2] == ["UVCHEAP/USD", "UVBIG/USD"]  # no price floor for coins; $10M beats $1M
    assert svc.liquid_symbols("crypto", 10, min_price=1.0) == ["UVBIG/USD"]


def test_synthetic_scan_and_stale_while_revalidate():
    svc = UniverseService(cache=UniverseCache())
    first = svc.scan_result("crypto")
    assert len(first.rows) == 15 and all(r["price"] > 0 for r in first.rows)
    assert len(svc.scan("stocks")) == len(synthetic_assets("stocks"))

    key = svc._key("crypto")
    mono, result = svc.cache.scans[key]
    svc.cache.scans[key] = (mono - 600, result)  # 10 minutes old: stale but servable
    stale = svc.scan_result("crypto", allow_stale=True)
    assert stale.as_of == first.as_of  # answered instantly from the old scan...
    deadline = time.monotonic() + 10
    while svc.cache.scans[key][1].as_of == first.as_of and time.monotonic() < deadline:
        time.sleep(0.02)
    assert svc.cache.scans[key][1].as_of > first.as_of  # ...while a fresh one was fetched behind it

    with pytest.raises(ValueError):
        svc.scan("options")


# ---------------------------------------------------------------------------
# Bulk daily panel
# ---------------------------------------------------------------------------
def test_daily_panel_bulk_fetches_once_then_reads_db():
    day = datetime(2023, 6, 1, tzinfo=timezone.utc)
    bars = {s: [_daily(day + timedelta(days=i), 10 + i + k) for i in range(30)]
            for k, s in enumerate(["UVPA", "UVPB", "UVPC/USD"])}
    fake = FakeAlpaca(bars=bars)
    fake.page_size = 25
    svc = fake.service()
    start, end = day - timedelta(days=2), day + timedelta(days=40)
    panel = svc.daily_panel(["uvpa", "UVPB", "UVPC/USD", "UVPEMPTY"], start, end)
    assert set(panel) == {"UVPA", "UVPB", "UVPC/USD"}  # no-data symbols omitted
    frame = panel["UVPA"]
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(frame.index, pd.DatetimeIndex) and str(frame.index.tz) == "UTC"
    assert frame.index.is_monotonic_increasing and len(frame) == 30
    assert frame["close"].iloc[0] == 10 and panel["UVPB"]["close"].iloc[-1] == 40
    stock_calls, crypto_calls = fake.count("/v2/stocks/bars"), fake.count("/v1beta3/crypto/us/bars")
    assert crypto_calls >= 1 and stock_calls >= 1
    # Every stock symbol travels in one multi-symbol request (then pagination).
    assert set(fake.calls[0].url.params["symbols"].split(",")) <= {"UVPA", "UVPB", "UVPEMPTY"}

    again = svc.daily_panel(["UVPA", "UVPB", "UVPC/USD", "UVPEMPTY"], start, end)
    assert fake.count("/v2/stocks/bars") == stock_calls  # served from market_bars
    pd.testing.assert_frame_equal(again["UVPA"], frame)


def test_daily_panel_failed_batch_is_retried_later():
    day = datetime(2022, 2, 1, tzinfo=timezone.utc)
    fake = FakeAlpaca(bars={"UVFAIL": [_daily(day + timedelta(days=i), 5 + i) for i in range(5)]},
                      fail_bars_for={"UVFAIL"})
    svc = fake.service()
    start, end = day - timedelta(days=1), day + timedelta(days=10)
    with pytest.raises(Exception, match="All bars requests failed"):
        svc.daily_panel(["UVFAIL"], start, end)
    fake.fail_bars_for = set()
    assert len(svc.daily_panel(["UVFAIL"], start, end)["UVFAIL"]) == 5  # no false watermark was written


class CountingSynthetic(SyntheticMarketData):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def get_bars(self, *args, **kwargs):
        self.calls += 1
        return super().get_bars(*args, **kwargs)


def test_daily_panel_synthetic_read_through():
    provider = CountingSynthetic()
    svc = UniverseService(market_data=provider, cache=UniverseCache())
    start = NOW - timedelta(days=300)
    panel = svc.daily_panel(["UVSA", "UVSB", "UVSC/USD"], start, NOW)
    assert provider.calls == 3 and len(panel["UVSA"]) > 150 and len(panel["UVSC/USD"]) > 250
    svc.daily_panel(["UVSA", "UVSB", "UVSC/USD"], start, NOW)
    assert provider.calls == 3  # everything cached
    expected = provider.get_bars("UVSA", start, NOW)
    assert panel["UVSA"]["close"].iloc[-1] == pytest.approx(expected[-1].close)
    assert svc.daily_panel([], start, NOW) == {}


# ---------------------------------------------------------------------------
# Prices and charts
# ---------------------------------------------------------------------------
def test_latest_prices_synthetic_and_alpaca():
    svc = UniverseService(cache=UniverseCache())
    prices = svc.latest_prices(["AAPL", "btcusd", "BTC/USD"])
    synth = SyntheticMarketData()
    assert prices == {"AAPL": synth.get_latest_price("AAPL"), "BTC/USD": synth.get_latest_price("BTC/USD")}

    fake = FakeAlpaca(snaps={"UVQ": _snap(12.5, 12, 10), "UVQC/USD": _snap(3.25, 3, 10)})
    asvc = fake.service()
    assert asvc.latest_prices(["UVQ", "UVQC/USD", "UVUNKNOWN"]) == {"UVQ": 12.5, "UVQC/USD": 3.25}
    calls = len(fake.calls)
    asvc.latest_prices(["UVQ"])
    assert len(fake.calls) == calls  # within the 5 s price cache
    fake.snaps["UVQ"] = _snap(13.0, 12, 10)
    assert asvc.latest_prices(["UVQ"], max_age_seconds=0) == {"UVQ": 13.0}


def test_history_ranges_synthetic():
    svc = UniverseService(cache=UniverseCache())
    lengths = {}
    for r in ("1D", "1W", "1M", "1Y", "5Y"):
        pts = svc.history("MSFT", r)
        assert pts and all(set(p) == {"t", "price"} and p["price"] > 0 for p in pts)
        ts = [datetime.fromisoformat(p["t"]) for p in pts]
        assert ts == sorted(ts) and all(t.tzinfo is not None for t in ts)
        lengths[r] = len(pts)
    # 1D: a full 5-minute session has 79 points; during market hours the chart
    # (correctly) stops at "now", so fewer. 1W: 5 days x 30-min (+ today's part).
    assert 1 <= lengths["1D"] <= 79 and 56 <= lengths["1W"] <= 70
    assert 18 <= lengths["1M"] <= 24 and 245 <= lengths["1Y"] <= 265 and lengths["5Y"] > 1200
    one_day = svc.history("MSFT", "1D")
    assert len({p["t"][:10] for p in one_day}) == 1  # a single session
    daily = svc.history("MSFT", "1M")
    # Intraday ends at that session's daily close (compare by date: before the
    # open, the latest daily bar is for a session the 1D chart doesn't show yet).
    closes = {p["t"][:10]: p["price"] for p in daily}
    if len(one_day) == 79:  # only a finished session ends at its close
        assert one_day[-1]["price"] == pytest.approx(closes[one_day[-1]["t"][:10]])
    assert svc.history("MSFT", "1D") == one_day  # deterministic
    assert svc.history("ETH/USD", "1W")
    with pytest.raises(ValueError):
        svc.history("MSFT", "10Y")


def test_bridge_is_pinned_and_bounded():
    import numpy as np

    path = _bridge(np.random.default_rng(1), 100.0, 104.0, 50, 98.0, 106.0)
    assert path[0] == pytest.approx(100.0) and path[-1] == pytest.approx(104.0)
    assert min(path) >= 98.0 and max(path) <= 106.0


class IntradayProvider(SyntheticMarketData):
    """Daily bars from synthetic; intraday bars end 20 minutes ago (a live session)."""

    def get_bars(self, symbol, start, end, timeframe="1Day", adjustment="all"):
        if timeframe == "1Day":
            # Alpaca stamps daily bars at midnight New York time (05:00 UTC).
            today = datetime.now(timezone.utc).replace(hour=5, minute=0, second=0, microsecond=0)
            days = [today - timedelta(days=i) for i in range(40)][::-1]
            return [Bar(symbol, d, 40, 41, 39, 40.0, 1e6) for d in days if start <= d <= end]
        last = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=20)
        return [Bar(symbol, last - timedelta(minutes=5 * i), 10, 10, 10, 10.0 + i, 100, timeframe) for i in range(10)][::-1]


def test_history_live_point_alpaca_mode():
    fake = FakeAlpaca(snaps={"UVLIVE": _snap(42.0, 40.0, 10)})
    svc = fake.service(market_data=IntradayProvider())
    pts = svc.history("UVLIVE", "1D")
    assert len(pts) == 11 and pts[-1]["price"] == 42.0  # live trade appended after the last bar
    assert datetime.fromisoformat(pts[-1]["t"]) > datetime.fromisoformat(pts[-2]["t"])
    daily = svc.history("UVLIVE", "1M")
    assert daily[-1]["price"] == 42.0  # the current session's partial bar shows the live price
    assert daily[-2]["price"] == 40.0  # finished sessions are left alone
    assert len(daily) == len(svc.history("UVLIVE", "1M"))  # no extra point appended to daily charts


# ---------------------------------------------------------------------------
# Model picks and the Markets API
# ---------------------------------------------------------------------------
@pytest.fixture()
def picks_run():
    from central_trading.autotrader.models import ModelRun

    result = {"as_of": NOW.isoformat(), "model_used": "factor_rules", "skill": False, "universe_size": 2,
              "models": [], "track_record": {},
              "picks": [{"symbol": "MSFT", "name": "Microsoft", "score": 1.5, "rank": 1, "percentile": 100.0,
                         "expected_edge_annual": None, "drivers": [{"factor": "mom_12_1", "value": 0.4, "effect": "+"}]},
                        {"symbol": "AAPL", "name": "Apple", "score": -0.5, "rank": 2, "percentile": 50.0,
                         "expected_edge_annual": None, "drivers": []}]}
    with session_scope() as s:
        # Start clean: other test modules (auto-traders, the v2 flow) store real
        # model runs in the shared test DB, which would rank crypto too.
        s.execute(delete(ModelRun))
        run = ModelRun(asset_class="stocks", kind="picks", result=result, created_at=NOW + timedelta(days=3650))
        s.add(run)
        s.flush()
        run_id = run.id
    yield run_id
    with session_scope() as s:
        s.execute(delete(ModelRun).where(ModelRun.id == run_id))


def test_latest_picks(picks_run):
    picks = UniverseService(cache=UniverseCache()).latest_picks("stocks")
    assert picks["MSFT"]["rank"] == 1 and picks["AAPL"]["score"] == -0.5


@pytest.fixture(scope="module")
def client():
    from central_trading.api.app import create_app

    with TestClient(create_app()) as c:
        yield c


def _auth(client, email: str) -> dict:
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_markets_api_table(client, picks_run):
    h = _auth(client, "markets@example.com")
    assert client.get("/api/markets/stocks").status_code == 401
    body = client.get("/api/markets/stocks?limit=500", headers=h).json()
    assert body["total"] == len(synthetic_assets("stocks")) and body["model_ranked"] is True
    assert {"as_of", "rows", "total"} <= set(body)
    by = {r["symbol"]: r for r in body["rows"]}
    assert by["MSFT"]["score"] == 1.5 and by["MSFT"]["rank"] == 1 and by["SPY"]["score"] is None

    ranked = client.get("/api/markets/stocks?sort=score&dir=desc&limit=3", headers=h).json()["rows"]
    assert [r["symbol"] for r in ranked[:2]] == ["MSFT", "AAPL"]  # unranked rows sink to the bottom
    up = client.get("/api/markets/stocks?sort=price&dir=asc&limit=500", headers=h).json()["rows"]
    assert [r["price"] for r in up] == sorted(r["price"] for r in up)
    page2 = client.get("/api/markets/stocks?sort=symbol&dir=asc&limit=10&offset=10", headers=h).json()
    assert len(page2["rows"]) == 10 and page2["rows"][0]["symbol"] == sorted(by)[10]

    found = client.get("/api/markets/stocks?q=apple", headers=h).json()
    assert found["rows"][0]["symbol"] == "AAPL"
    exact = client.get("/api/markets/stocks?q=T&sort=price", headers=h).json()["rows"]
    assert exact[0]["symbol"] == "T"  # exact ticker first, then partial matches
    crypto = client.get("/api/markets/crypto", headers=h).json()
    assert crypto["total"] == 15 and crypto["model_ranked"] is False
    assert client.get("/api/markets/crypto?q=btc", headers=h).json()["rows"][0]["symbol"] == "BTC/USD"
    assert client.get("/api/markets/stocks?optionable=true", headers=h).json()["total"] == body["total"]
    assert client.get("/api/markets/forex", headers=h).status_code == 422
    assert client.get("/api/markets/stocks?sort=bogus", headers=h).status_code == 422


def test_markets_api_quote(client, picks_run):
    h = _auth(client, "quote@example.com")
    q = client.get("/api/markets/quote?symbol=msft&range=1W", headers=h).json()
    assert q["symbol"] == "MSFT" and q["name"] == "Microsoft Corporation"
    assert q["price"] > 0 and isinstance(q["change_pct"], float) and len(q["points"]) > 20
    assert q["pick"]["rank"] == 1 and q["pick"]["drivers"][0]["factor"] == "mom_12_1"
    btc = client.get("/api/markets/quote?symbol=BTC-USD&range=1d", headers=h).json()
    assert btc["symbol"] == "BTC/USD" and btc["pick"] is None and btc["points"]
    assert client.get("/api/markets/quote?symbol=MSFT&range=7Y", headers=h).status_code == 422
    assert client.get("/api/markets/quote?range=1D", headers=h).status_code == 422
