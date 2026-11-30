"""Long-history research data: point-in-time fundamentals, raw prices, membership masks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from central_trading.ingestion.history import sec
from central_trading.ingestion.history.yahoo import _frame, yahoo_symbol


def _fact(val, end, filed, start=None, form="10-K"):
    f = {"val": val, "end": end, "filed": filed, "form": form, "fy": 2020, "fp": "FY"}
    if start:
        f["start"] = start
    return f


def _facts():
    usd = lambda *fs: {"units": {"USD": list(fs)}}  # noqa: E731
    return {"facts": {
        "us-gaap": {
            "Assets": usd(_fact(100, "2019-12-31", "2020-02-20"), _fact(120, "2020-12-31", "2021-02-18"),
                          _fact(125, "2021-03-31", "2021-05-01", form="10-Q")),
            "StockholdersEquity": usd(_fact(50, "2020-12-31", "2021-02-18")),
            "NetIncomeLoss": usd(_fact(10, "2020-12-31", "2021-02-18", start="2020-01-01"),
                                 _fact(3, "2021-03-31", "2021-05-01", start="2021-01-01", form="10-Q")),
            "NetCashProvidedByUsedInOperatingActivities": usd(_fact(14, "2020-12-31", "2021-02-18",
                                                                    start="2020-01-01")),
            "GrossProfit": usd(_fact(40, "2020-12-31", "2021-02-18", start="2020-01-01")),
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            _fact(10, "2021-01-31", "2021-02-18")]}}},
    }}


def test_values_are_usable_only_after_filing():
    s = sec.company_series(_facts())
    assets = s["assets"]
    # FY2020 assets (120) filed 2021-02-18 -> usable from 2021-02-19, not at period end 2020-12-31.
    assert assets.loc[pd.Timestamp("2021-02-19")] == 120
    assert pd.Timestamp("2020-12-31") not in assets.index
    # Quarterly balance sheet updates the instant series; the 10-Q *flow* doesn't touch annual income.
    assert assets.iloc[-1] == 125
    assert list(s["net_income"]) == [10.0]
    assert s["asset_growth"].iloc[-1] == pytest.approx(0.2)


def test_build_features_uses_traded_price_and_no_lookahead():
    s = {"XYZ": sec.company_series(_facts())}
    idx = pd.date_range("2021-02-10", "2021-03-10", freq="B", tz="UTC")
    close_raw = pd.DataFrame({"XYZ": 5.0}, index=idx)  # mcap = 10 shares x $5 = 50
    f = sec.build_features(s, close_raw)
    before, after = pd.Timestamp("2021-02-18", tz="UTC"), pd.Timestamp("2021-02-19", tz="UTC")
    assert np.isnan(f["book_to_market"].loc[before, "XYZ"])  # filed that day: not yet usable
    assert f["book_to_market"].loc[after, "XYZ"] == pytest.approx(50 / 50)
    assert f["earnings_yield"].loc[after, "XYZ"] == pytest.approx(10 / 50)
    assert f["gross_profitability"].loc[after, "XYZ"] == pytest.approx(40 / 120)
    assert f["accruals"].loc[after, "XYZ"] == pytest.approx((10 - 14) / 120)


def test_stale_fundamentals_expire():
    s = {"XYZ": sec.company_series(_facts())}
    idx = pd.date_range("2021-02-19", "2023-01-02", freq="B", tz="UTC")
    f = sec.build_features(s, pd.DataFrame({"XYZ": 5.0}, index=idx))
    assert np.isfinite(f["book_to_market"].loc["2021-06-01", "XYZ"])
    assert np.isnan(f["book_to_market"].loc["2022-12-30", "XYZ"])  # >15 months since last filing


def test_client_requires_contact_email(monkeypatch):
    with pytest.raises(RuntimeError, match="SEC_CONTACT_EMAIL"):
        sec.SecClient(contact_email="")


def test_yahoo_frame_adjusts_and_keeps_traded_price():
    day = 86400
    t0 = 1_600_000_000
    result = {
        "timestamp": [t0, t0 + day, t0 + 2 * day],
        "indicators": {"quote": [{"open": [100, 100, 26], "high": [101, 101, 27], "low": [99, 99, 25],
                                  "close": [25.0, 25.0, 26.0], "volume": [10, 10, 40]}],
                       "adjclose": [{"adjclose": [24.0, 24.5, 26.0]}]},
        # 4-for-1 split effective on the third day: Yahoo's close is already split-adjusted.
        "events": {"splits": {"x": {"date": t0 + 2 * day, "numerator": 4, "denominator": 1}}},
    }
    df = _frame(result)
    assert list(df["close"]) == pytest.approx([24.0, 24.5, 26.0])  # dividend+split adjusted
    assert list(df["close_raw"]) == pytest.approx([100.0, 100.0, 26.0])  # what actually traded
    assert yahoo_symbol("BRK.B") == "BRK-B"


def test_membership_mask_limits_universe():
    from central_trading.ml.stocks import prepare_dataset

    days = pd.bdate_range("2019-01-01", periods=600, tz="UTC")
    rng = np.random.default_rng(0)
    panel = {s: pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1e6}, index=days)
             for s in [f"S{i}" for i in range(12)]
             for p in [100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))]}
    member = pd.DataFrame(True, index=days[:1], columns=list(panel))
    member["S0"] = False  # never a member
    later = pd.DataFrame(False, index=days[400:401], columns=list(panel))
    later.loc[:, [f"S{i}" for i in range(1, 12)]] = True
    later["S1"] = False  # dropped from the index on day 400
    ds = prepare_dataset(panel, None, 21, membership=pd.concat([member, later]))
    syms = ds.features.index.get_level_values("symbol")
    dates = ds.features.index.get_level_values("date")
    assert "S0" not in set(syms)
    assert (dates[syms == "S1"] < days[400]).all()
