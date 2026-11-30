"""Point-in-time company fundamentals from SEC EDGAR (free, no account).

Source: the XBRL "company facts" API (``data.sec.gov/api/xbrl/companyfacts``):
every number a company has tagged in its 10-K/10-Q filings since XBRL became
mandatory (2009 for large companies, 2011 for all), each with the date it was
**filed**. That filing date is what makes the data point-in-time: a value is
used only from the day after it was filed, never from the end of the period
it describes (a 10-K for December is typically filed in February; using it in
January would be look-ahead bias).

The SEC's fair-access rules: identify yourself with a contact email in the
User-Agent (``SEC_CONTACT_EMAIL`` in .env; never logged) and stay under 10
requests per second (we use 5). Responses are cached per company.

Factors built here, each a published anomaly:

=====================  ======================================  ==============================
feature                definition                              source (sign)
=====================  ======================================  ==============================
book_to_market         book equity / market cap                Fama & French (1992) (+)
gross_profitability    annual gross profit / total assets      Novy-Marx (2013) (+)
asset_growth           total assets / total assets 1 year ago  Cooper, Gulen & Schill (2008) (-)
accruals               (net income - operating cash flow)      Sloan (1996) (-)
                       / total assets
earnings_yield         annual net income / market cap          Basu (1977) (+)
=====================  ======================================  ==============================

Market cap = shares outstanding (from the filing's cover page) x the price
that actually traded that day (``close_raw`` from the Yahoo history).
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ...config import DATA_DIR, get_settings

log = logging.getLogger(__name__)
CACHE_DIR = DATA_DIR / "history" / "sec"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# Concepts companies use for the same line item (tried in order, merged).
CONCEPTS = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
INSTANT = {"assets", "equity"}
SEC_FEATURES = ["book_to_market", "gross_profitability", "asset_growth", "accruals", "earnings_yield"]


class SecClient:
    def __init__(self, contact_email: str | None = None, cache_dir: Path = CACHE_DIR, rate_per_sec: float = 5.0):
        email = contact_email if contact_email is not None else get_settings().sec_contact_email
        if not email:
            raise RuntimeError("Set SEC_CONTACT_EMAIL in .env: the SEC requires a contact email from automated clients")
        self.cache_dir = Path(cache_dir)
        self.client = httpx.Client(headers={"User-Agent": f"CentralTrading research {email}",
                                            "Accept-Encoding": "gzip, deflate"}, timeout=60)
        self.gap = 1.0 / rate_per_sec
        self._lock, self._last = threading.Lock(), 0.0

    def _get(self, url: str) -> httpx.Response:
        for attempt in range(5):
            with self._lock:
                wait = self.gap - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            r = self.client.get(url)
            if r.status_code in (429, 503):
                time.sleep(2 ** (attempt + 1))
                continue
            return r
        raise RuntimeError(f"SEC throttled {url} repeatedly")

    def ticker_map(self) -> dict[str, int]:
        """Current ticker -> CIK. (Old tickers of renamed companies aren't in it.)"""
        path = self.cache_dir / "company_tickers.json"
        if not path.exists() or time.time() - path.stat().st_mtime > 7 * 86400:
            r = self._get(TICKERS_URL)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(r.text)
        rows = json.loads(path.read_text()).values()
        return {str(r["ticker"]).upper().replace("-", "."): int(r["cik_str"]) for r in rows}

    def facts(self, cik: int, max_age_days: float = 30) -> dict | None:
        path = self.cache_dir / f"CIK{cik:010d}.json.gz"
        if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
            return json.loads(gzip.decompress(path.read_bytes()))
        r = self._get(FACTS_URL.format(cik=cik))
        if r.status_code == 404:
            return None
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(r.content))
        return r.json()


# --------------------------------------------------------------------------- point-in-time series

def _facts_frame(facts: dict, names: list[str], unit: str = "USD", taxonomy: str = "us-gaap") -> pd.DataFrame:
    rows = []
    for name in names:
        for f in (((facts.get("facts") or {}).get(taxonomy) or {}).get(name) or {}).get("units", {}).get(unit, []):
            if f.get("form", "").startswith(("10-K", "10-Q", "20-F", "40-F")) and f.get("filed") and f.get("end"):
                rows.append({"start": f.get("start"), "end": f["end"], "filed": f["filed"], "val": f["val"],
                             "form": f["form"]})
    if not rows:
        return pd.DataFrame(columns=["start", "end", "filed", "val", "form"])
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.dropna(subset=["end", "filed"])


def _point_in_time(df: pd.DataFrame, annual: bool) -> pd.Series:
    """Value known on each filing date: the latest period end reported so far.

    ``annual`` keeps only ~1-year duration facts (flows from 10-Ks); otherwise
    instant facts (balance sheet) from any filing. Restatements simply become
    a newer filing of the same period, which replaces the old value from the
    day it was filed, as a trader would have seen it.
    """
    if df.empty:
        return pd.Series(dtype=float)
    if annual:
        dur = (df["end"] - df["start"]).dt.days
        df = df[(dur >= 340) & (dur <= 390)]
    else:
        df = df[df["start"].isna()]
    df = df.sort_values(["filed", "end"])
    out, best_end = {}, pd.Timestamp.min
    for filed, g in df.groupby("filed", sort=True):
        latest = g.loc[g["end"].idxmax()]
        if latest["end"] >= best_end:
            best_end = latest["end"]
            out[filed] = float(latest["val"])
    s = pd.Series(out, dtype=float)
    s.index = pd.DatetimeIndex(s.index) + pd.Timedelta(days=1)  # usable the day after filing
    return s


def _year_ago_growth(df: pd.DataFrame) -> pd.Series:
    """Annual balance-sheet growth known at each 10-K filing: value(end) / value(end - 1y)."""
    k = df[df["start"].isna() & df["form"].str.startswith("10-K")].sort_values("filed")
    if k.empty:
        return pd.Series(dtype=float)
    by_end = k.drop_duplicates("end", keep="last").set_index("end")["val"].sort_index()
    out = {}
    for _, row in k.drop_duplicates("end", keep="last").iterrows():
        prev = by_end[(by_end.index <= row["end"] - pd.Timedelta(days=330)) &
                      (by_end.index >= row["end"] - pd.Timedelta(days=400))]
        if len(prev) and prev.iloc[-1] > 0:
            out[row["filed"] + pd.Timedelta(days=1)] = row["val"] / prev.iloc[-1] - 1
    return pd.Series(out, dtype=float).sort_index()


def company_series(facts: dict) -> dict[str, pd.Series]:
    """Point-in-time fundamentals for one company (index = first usable date)."""
    s: dict[str, pd.Series] = {}
    for key, names in CONCEPTS.items():
        s[key] = _point_in_time(_facts_frame(facts, names), annual=key not in INSTANT)
    if s["gross_profit"].empty and not s["revenue"].empty and not s["cost_of_revenue"].empty:
        rev, cost = s["revenue"], s["cost_of_revenue"]
        idx = rev.index.union(cost.index)
        s["gross_profit"] = (rev.reindex(idx).ffill() - cost.reindex(idx).ffill()).dropna()
    s["asset_growth"] = _year_ago_growth(_facts_frame(facts, CONCEPTS["assets"]))
    shares = _facts_frame(facts, ["EntityCommonStockSharesOutstanding"], unit="shares", taxonomy="dei")
    if not shares.empty:
        sh = shares.sort_values("filed").drop_duplicates("filed", keep="last")
        s["shares"] = pd.Series(sh["val"].to_numpy(dtype=float),
                                index=pd.DatetimeIndex(sh["filed"]) + pd.Timedelta(days=1))
    else:
        s["shares"] = pd.Series(dtype=float)
    return s


def build_features(series_by_symbol: dict[str, dict[str, pd.Series]], close_raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Daily dates x symbols frames of ``SEC_FEATURES`` (NaN where unknown).

    ``close_raw`` is the traded (unadjusted) close, dates x symbols, UTC index.
    Fundamentals are carried forward for at most 15 months after a filing, so
    a company that stops filing doesn't keep stale numbers forever.
    """
    idx = close_raw.index

    def daily(sym: str, key: str) -> pd.Series:
        ser = series_by_symbol.get(sym, {}).get(key)
        if ser is None or ser.empty:
            return pd.Series(np.nan, index=idx)
        ser = ser[~ser.index.duplicated(keep="last")].sort_index()
        ser.index = ser.index.tz_localize("UTC") if ser.index.tz is None else ser.index
        return ser.reindex(ser.index.union(idx)).ffill(limit=None).reindex(idx).where(
            _age_ok(ser.index, idx))

    out = {k: {} for k in SEC_FEATURES}
    for sym in close_raw.columns:
        mcap = daily(sym, "shares") * close_raw[sym]
        mcap = mcap.where(mcap > 0)
        assets = daily(sym, "assets").where(lambda a: a > 0)
        out["book_to_market"][sym] = daily(sym, "equity") / mcap
        out["gross_profitability"][sym] = daily(sym, "gross_profit") / assets
        out["asset_growth"][sym] = daily(sym, "asset_growth")
        out["accruals"][sym] = (daily(sym, "net_income") - daily(sym, "cfo")) / assets
        out["earnings_yield"][sym] = daily(sym, "net_income") / mcap
    return {k: pd.DataFrame(v, index=idx) for k, v in out.items()}


def _age_ok(filed: pd.DatetimeIndex, idx: pd.DatetimeIndex, max_days: int = 456) -> np.ndarray:
    """True where the most recent filing is at most ``max_days`` (15 months) old."""
    f = filed.tz_convert("UTC") if filed.tz is not None else filed.tz_localize("UTC")
    # Integer nanoseconds on both sides: pandas may store either index in
    # seconds or microseconds, and raw integers of different units don't compare.
    f_ns, i_ns = f.as_unit("ns").asi8, idx.tz_convert("UTC").as_unit("ns").asi8
    pos = np.searchsorted(f_ns, i_ns, side="right") - 1
    age_days = (i_ns - f_ns[np.clip(pos, 0, None)]) / 86_400e9
    return (pos >= 0) & (age_days <= max_days)


__all__ = ["SEC_FEATURES", "SecClient", "build_features", "company_series"]
