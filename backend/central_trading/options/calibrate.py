"""Fit the skew model to *real* option prices, and measure its error.

Backtests have to price options from a volatility index, because years of
historical option quotes are expensive. A wrong skew would quietly inflate
or deflate every result, so we check the model against reality: Alpaca's
historical daily bars for actual SPY options, which start in 2024.

Sample: for each monthly expiry, the puts and calls our strategy would
trade (about 3-12% out of the money), on every day they traded from
~45 days to ~7 days before expiry. For each observation we back out the
market's implied volatility from the real closing price and compare it with
the model's. Parameters are chosen by grid search to minimise the median
absolute implied-vol error (in volatility points), which treats cheap far
OTM and pricier near-the-money options evenly.

    python -m central_trading.options calibrate
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from .data import options_frame
from .pricing import implied_vol, occ_symbol
from .surface import SkewModel

PUT_MONEYNESS = (0.97, 0.94, 0.91, 0.88)
CALL_MONEYNESS = (1.03, 1.06)


def third_friday(year: int, month: int) -> date:
    d = date(year, month, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def collect_samples(settings: Settings | None = None, symbol: str = "SPY", start: date = date(2024, 3, 1)) -> pd.DataFrame:
    settings = settings or get_settings()
    frame = options_frame(symbol, years=4, settings=settings)
    client = httpx.Client(base_url=settings.alpaca_data_url, timeout=60.0, headers={
        "APCA-API-KEY-ID": settings.alpaca_api_key or "", "APCA-API-SECRET-KEY": settings.alpaca_api_secret or ""})
    contracts: dict[str, tuple[date, str, float]] = {}
    today = datetime.now(timezone.utc).date()
    y, m = start.year, start.month
    while True:
        expiry = third_friday(y, m)
        if expiry > today - timedelta(days=7):
            break
        anchor = expiry - timedelta(days=45)
        spot = frame["close"].loc[:pd.Timestamp(anchor)]
        if len(spot):
            s0 = float(spot.iloc[-1])
            for kind, grid in (("P", PUT_MONEYNESS), ("C", CALL_MONEYNESS)):
                for mny in grid:
                    k = round(s0 * mny)
                    contracts[occ_symbol(symbol, expiry, kind, k)] = (expiry, kind, float(k))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    rows = []
    symbols = list(contracts)
    for i in range(0, len(symbols), 25):
        params = {"symbols": ",".join(symbols[i : i + 25]), "timeframe": "1Day", "limit": 10000,
                  "start": f"{start - timedelta(days=60)}T00:00:00Z", "end": f"{today}T00:00:00Z"}
        while True:
            body = client.get("/v1beta1/options/bars", params=params).json()
            for sym, bars in (body.get("bars") or {}).items():
                expiry, kind, strike = contracts[sym]
                for b in bars:
                    d = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).date()
                    dte = (expiry - d).days
                    ts = pd.Timestamp(d)
                    if not 7 <= dte <= 50 or ts not in frame.index or b["c"] < 0.05:
                        continue
                    row = frame.loc[ts]
                    rows.append({"date": d, "symbol": sym, "kind": kind, "strike": strike, "dte": dte, "price": b["c"],
                                 "S": float(row.close), "index_vol": float(row.iv), "r": float(row.rate)})
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["T"] = df["dte"] / 365.0
    df["market_iv"] = [implied_vol(p, S, K, T, r, 0.013, k) for p, S, K, T, r, k in
                       zip(df.price, df.S, df.strike, df["T"], df.r, df.kind)]
    return df.dropna(subset=["market_iv"])


def model_iv(df: pd.DataFrame, atm_ratio: float, put_slope: float, call_slope: float) -> np.ndarray:
    atm = np.maximum(0.05, atm_ratio * df.index_vol.to_numpy())
    z = np.log(df.strike.to_numpy() / df.S.to_numpy()) / (atm * np.sqrt(df["T"].to_numpy()))
    slope = np.where(z < 0, put_slope, call_slope)
    return np.clip(atm * (1 - slope * z), 0.05, 3 * atm)


def fit(df: pd.DataFrame) -> tuple[SkewModel, dict]:
    best, best_err = None, math.inf
    for atm in np.arange(0.70, 1.061, 0.02):
        for ps in np.arange(0.0, 0.801, 0.025):
            for cs in np.arange(-0.10, 0.401, 0.05):
                err = float(np.median(np.abs(model_iv(df, atm, ps, cs) - df.market_iv)))
                if err < best_err:
                    best, best_err = (atm, ps, cs), err
    skew = SkewModel(atm_ratio=round(best[0], 3), put_slope=round(best[1], 3), call_slope=round(best[2], 3))
    return skew, error_report(df, skew)


def error_report(df: pd.DataFrame, skew: SkewModel) -> dict:
    from .pricing import price

    iv_err = np.abs(model_iv(df, skew.atm_ratio, skew.put_slope, skew.call_slope) - df.market_iv) * 100
    model_px = [price(S, K, T, r, 0.013, skew.iv(v, S, K, T), k) for S, K, T, r, v, k in
                zip(df.S, df.strike, df["T"], df.r, df.index_vol, df.kind)]
    px_err = np.abs(np.array(model_px) / df.price.to_numpy() - 1)
    return {
        "observations": int(len(df)), "contracts": int(df.symbol.nunique()),
        "period": f"{df.date.min()} to {df.date.max()}",
        "median_iv_error_vol_pts": round(float(np.median(iv_err)), 2),
        "p90_iv_error_vol_pts": round(float(np.percentile(iv_err, 90)), 2),
        "median_price_error_pct": round(float(np.median(px_err)) * 100, 1),
    }
