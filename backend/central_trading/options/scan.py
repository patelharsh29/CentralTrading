"""Volatility scanner: where are options expensive or cheap versus our forecast?

For every liquid optionable underlying:

    implied vol (ATM, ~30-45 days)   what the options market charges
    forecast vol (HAR, next ~30d)    what our model expects to be realised
    premium = implied / forecast - 1

and a plain label: **options rich** (premium >= +10%), **fair**, or
**options cheap** (premium <= -10%).

Why this comparison, and why it is the only options "signal" we show:

* Implied volatility exceeds subsequently realised volatility on average:
  the variance risk premium (Carr & Wu 2009, "Variance Risk Premiums";
  Bakshi & Kapadia 2003; Bollerslev, Tauchen & Zhou 2009). Sellers of
  options are paid for bearing crash risk.
* The cross-section of option returns is predicted by the gap between
  implied vol and a forecast of realised vol (Goyal & Saretto 2009,
  "Cross-section of option returns and volatility"). This is also the
  core rule in Sinclair (*Volatility Trading*, 2nd ed., ch. 5-6) and
  Natenberg (*Option Volatility and Pricing*, ch. 20): trade your volatility
  forecast against the market's, not a price direction.
* The +10% threshold is the same margin the strategy's entry rule uses
  (``SpreadRules.vrp_margin``), so the scanner and the outlook never disagree.

Honesty: "rich" is a description, not a promise. In our own SPY/QQQ/IWM
backtests (docs/architecture/10-options.md), selling defined-risk spreads
only when options looked rich earned ~2.5%/yr after costs, almost all of it
interest on idle cash. That is why there is no options auto-trader.

Forecasts: HAR-RV (Corsi 2009) on Garman-Klass daily variance. For SPY,
QQQ and IWM the forecast also uses the CBOE volatility index (HAR-IV;
Busch, Christensen & Nielsen 2011), the model validated out-of-sample in
the research doc.

Implied vol: from live Alpaca chain snapshots when market data is live.
In synthetic mode (tests, offline dev) there is no option market, so ATM
implied vol is *modeled* and every row says so (``iv_source``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable, Hashable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..config import Settings
from ..ingestion.service import IngestionService
from ..ingestion.storage import bars_to_frame
from .alpaca import AlpacaOptionsClient, OptionQuote, OptionsAPIError, today_new_york, with_model_greeks
from .backtest import DIVIDEND_YIELD
from .data import UNDERLYING_INDEX, options_frame
from .strategy import SpreadRules
from .surface import SkewModel
from .volatility import TRADING_DAYS, daily_variance, latest_forecast

log = logging.getLogger(__name__)

# ~65 of the most actively traded US option underlyings (OCC/Cboe volume
# rankings): broad and sector ETFs first, then the mega-cap and high-volume
# single names. Used when the market universe service isn't available.
LIQUID_OPTIONABLE: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU", "SMH", "KRE", "XBI",
    "GLD", "SLV", "GDX", "TLT", "HYG", "EEM", "EFA", "FXI", "USO", "ARKK",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "NFLX", "AVGO", "CRM", "ORCL", "INTC", "MU",
    "QCOM", "ADBE", "PYPL", "UBER", "SHOP", "PLTR", "COIN", "BA", "DIS", "JPM", "BAC", "WFC", "C", "GS", "XOM",
    "CVX", "PFE", "MRNA", "KO", "WMT", "COST", "NKE", "T", "VZ", "F", "GM",
)
INDEX_ETFS = frozenset(UNDERLYING_INDEX)  # have a CBOE volatility index -> HAR-IV forecast

RICH = SpreadRules().vrp_margin  # +10%: same margin as the entry rule
CHEAP = -0.10  # symmetric: options priced >=10% below the forecast
SCAN_TTL = 600.0  # seconds; implied vol moves intraday, forecasts once a day
ATM_DTE_RANGE = (25, 50)  # "about a month": brackets VIX's 30-day horizon and the 45-DTE trades
ATM_DTE_TARGET = 35
HISTORY_YEARS = 3  # enough for HAR's 504-day warm-up plus a year of fit
MIN_BARS = 300
DEFAULT_RATE = 0.04
# Typical half bid/ask as a fraction of option price. Index ETFs are the
# tightest markets in the world; single names are wider (our backtest's
# HALF_SPREAD values for the ETFs, a conservative 4% for everything else).
HALF_SPREAD_DEFAULT = 0.04


def dividend_yield(symbol: str) -> float:
    """Rough continuous dividend yield. Only matters at the second decimal for 45-day options."""
    return DIVIDEND_YIELD.get(symbol, 0.005)


class TTLCache:
    """Tiny thread-safe in-process cache: results are recomputed after ``ttl`` seconds.

    In-process is enough: every value here can be recomputed from data we
    already store, so losing the cache on restart only costs one slow call.
    """

    def __init__(self, ttl: float) -> None:
        self.ttl = ttl
        self._data: dict[Hashable, tuple[float, object]] = {}
        self._lock = threading.Lock()
        self._key_locks: dict[Hashable, threading.Lock] = {}

    def get_or_compute(self, key: Hashable, compute: Callable[[], object], refresh: bool = False):
        with self._lock:
            hit = self._data.get(key)
            if hit and not refresh and time.monotonic() - hit[0] < self.ttl:
                return hit[1]
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:  # one computation per key at a time; latecomers reuse its result
            with self._lock:
                hit = self._data.get(key)
                if hit and not refresh and time.monotonic() - hit[0] < self.ttl:
                    return hit[1]
            value = compute()
            with self._lock:
                self._data[key] = (time.monotonic(), value)
            return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_SCAN_CACHE = TTLCache(SCAN_TTL)
_REFERENCE_CACHE = TTLCache(SCAN_TTL)


# -- inputs ------------------------------------------------------------------
@dataclass
class VolInputs:
    """Everything the volatility comparison needs for one underlying."""

    symbol: str
    bars: pd.DataFrame  # daily open/high/low/close, tz-naive date index
    implied: pd.Series | None  # CBOE vol index level (decimal) for index ETFs, else None
    vix: float | None
    vix3m: float | None
    rate: float

    @property
    def spot(self) -> float:
        return float(self.bars["close"].iloc[-1])


def daily_frame(symbol: str, settings: Settings, years: int = HISTORY_YEARS) -> pd.DataFrame:
    """Split/dividend-adjusted daily bars with a tz-naive date index.

    Adjusted, not raw: an unadjusted split looks like a 50-75% one-day move
    and would wreck any volatility estimate. (Strikes need raw prices, but
    today's price is the same either way; adjustment only rescales history.)
    """
    end = datetime.now(timezone.utc)
    bars = IngestionService(settings).get_bars(symbol, end - timedelta(days=int(365.25 * years) + 10), end)
    frame = bars_to_frame(bars)
    if frame.empty:
        return frame
    frame.index = pd.DatetimeIndex(frame.index.tz_convert("America/New_York").date)
    return frame[~frame.index.duplicated(keep="last")]


def market_reference(settings: Settings) -> dict:
    """Market-wide VIX, 3-month VIX and T-bill rate (from the SPY options frame).

    The VIX term structure is a *market* stress gauge (Simon & Campasano
    2014): when VIX trades above VIX3M, short-volatility trades of every
    kind do badly, so we apply it to single names too.
    """
    def compute() -> dict:
        try:
            frame = options_frame("SPY", years=2, settings=settings)
            last = frame.iloc[-1]
            vix3m = float(last.vix3m) if "vix3m" in frame and np.isfinite(last.vix3m) else None
            return {"vix": float(last.vix), "vix3m": vix3m, "rate": float(last.rate), "as_of": frame.index[-1].date().isoformat()}
        except Exception as exc:  # noqa: BLE001 - reference data is optional context, never fatal
            log.warning("VIX/T-bill reference data unavailable: %s", exc)
            return {"vix": None, "vix3m": None, "rate": DEFAULT_RATE, "as_of": None}

    return _REFERENCE_CACHE.get_or_compute(("reference", settings.market_data_provider), compute)  # type: ignore[return-value]


def load_vol_inputs(symbol: str, settings: Settings, years: int = HISTORY_YEARS) -> VolInputs:
    symbol = symbol.upper()
    if symbol in INDEX_ETFS:
        frame = options_frame(symbol, years=years, settings=settings)
        last = frame.iloc[-1]
        vix3m = float(last.vix3m) if np.isfinite(last.vix3m) else None
        return VolInputs(symbol, frame[["open", "high", "low", "close"]], frame["iv"], float(last.vix), vix3m,
                         float(last.rate))
    bars = daily_frame(symbol, settings, years)
    if bars.empty:
        raise ValueError(f"No price history for {symbol}")
    ref = market_reference(settings)
    return VolInputs(symbol, bars[["open", "high", "low", "close"]], None, ref["vix"], ref["vix3m"], ref["rate"])


# -- volatility numbers ------------------------------------------------------
def realized_vol(bars: pd.DataFrame, days: int = 21) -> float | None:
    """Annualised Garman-Klass + overnight vol over the last ``days`` sessions."""
    if len(bars) < days + 1:
        return None
    var = daily_variance(bars).iloc[-days:]
    return float(np.sqrt(TRADING_DAYS * var.mean()))


def forecast_vol(inputs: VolInputs) -> float | None:
    """HAR forecast of annualised vol over the next ~21 trading days, or None if too little history."""
    if len(inputs.bars) < MIN_BARS:
        return None
    try:
        f = latest_forecast(inputs.bars, inputs.implied)
    except (np.linalg.LinAlgError, ValueError) as exc:
        log.warning("HAR forecast failed for %s: %s", inputs.symbol, exc)
        return None
    return float(np.clip(f, 0.02, 3.0)) if math.isfinite(f) else None


def modeled_atm_iv(inputs: VolInputs, forecast: float | None = None, skew: SkewModel | None = None) -> float | None:
    """Stand-in ATM implied vol when there is no live option market (synthetic mode).

    * Index ETFs: the calibrated skew model's ATM level off the vol index
      (``atm_ratio * index``), exactly how the backtester prices options.
    * Single names: implied vol behaves like a forecast that leans on recent
      realised vol (option markets over-react to recent moves; Stein 1989,
      "Overreactions in the Options Market"), plus the usual premium of
      ~10% (Carr & Wu 2009). A deterministic per-symbol factor (0.85-1.15)
      spreads the names out so the scanner has rich, fair and cheap rows.

    This is for tests and demos only; every modeled number is labeled.
    """
    skew = skew or SkewModel()
    if inputs.implied is not None and len(inputs.implied.dropna()):
        return float(max(skew.floor, skew.atm_ratio * float(inputs.implied.dropna().iloc[-1])))
    recent = realized_vol(inputs.bars, 21)
    base = forecast if forecast is not None else recent
    if base is None or recent is None:
        return None
    u = int(hashlib.sha256(inputs.symbol.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return float((0.7 * base + 0.3 * recent) * 1.10 * (0.85 + 0.30 * u))


def atm_iv_from_chain(quotes: list[OptionQuote], spot: float, today: date, rate: float, q: float,
                      dte_range: tuple[int, int] = ATM_DTE_RANGE, target_dte: int = ATM_DTE_TARGET) -> dict | None:
    """ATM implied vol from a live chain.

    Take the expiry in the ~month window closest to ``target_dte``, then the
    call and put at the two strikes nearest the spot price, and average their
    implied vols. Averaging calls and puts cancels most of the error from a
    slightly wrong forward/dividend assumption (put-call parity; Hull ch. 11),
    and two strikes smooth out a single stale quote.
    """
    lo, hi = dte_range
    usable = [qt for qt in quotes if lo <= qt.dte(today) <= hi and qt.mid]
    if not usable:
        return None
    expiries = sorted({qt.expiry for qt in usable}, key=lambda e: abs((e - today).days - target_dte))
    for expiry in expiries:
        at = [with_model_greeks(qt, spot, rate, q, today) for qt in usable if qt.expiry == expiry]
        strikes = sorted({qt.strike for qt in at}, key=lambda k: abs(k - spot))[:2]
        ivs = [qt.iv for qt in at if qt.strike in strikes and qt.iv and 0.01 < qt.iv < 5.0]
        if len(ivs) >= 2:
            return {"iv": float(np.mean(ivs)), "expiry": expiry.isoformat(), "dte": (expiry - today).days,
                    "quotes": len(ivs)}
    return None


def classify(premium: float | None) -> tuple[str, str]:
    """(signal, plain-English meaning) for a volatility premium."""
    if premium is None:
        return "no data", "Not enough data to compare implied and forecast volatility."
    if premium >= RICH:
        return ("options rich", f"Options price {premium:.0%} more movement than our model expects. "
                "Option sellers are being paid more than usual; buyers are overpaying.")
    if premium <= CHEAP:
        return ("options cheap", f"Options price {-premium:.0%} less movement than our model expects. "
                "Protection (buying puts) is cheaper than usual; selling premium pays little.")
    return "fair", f"Options are priced close to our forecast ({premium:+.0%}). No volatility edge either way."


# -- the scanner -------------------------------------------------------------
def underlying_universe(settings: Settings, top_n: int = len(LIQUID_OPTIONABLE)) -> list[str]:
    """Most liquid optionable US underlyings: the market scanner's if available, else the built-in list."""
    try:
        from ..universe.service import UniverseService  # built in parallel; optional at import time

        symbols = UniverseService(settings).liquid_symbols("stocks", top_n, require_options=True)
        if symbols:
            # Always keep the three index ETFs with validated research, even if
            # the liquidity ranking were to drop one.
            return list(dict.fromkeys(["SPY", "QQQ", "IWM", *symbols]))[:max(top_n, 3)]
    except Exception as exc:  # noqa: BLE001 - ImportError or a data error: fall back, don't fail the page
        log.info("universe service unavailable for options scan (%s); using built-in list", exc)
    return list(LIQUID_OPTIONABLE[:top_n])


def market_client(settings: Settings) -> AlpacaOptionsClient | None:
    """Read-only chain client with the platform keys, or None (synthetic / not configured)."""
    if settings.market_data_provider == "synthetic" or not settings.alpaca_configured:
        return None
    return AlpacaOptionsClient.for_market_data(settings)


def _names(symbols: list[str]) -> dict[str, str]:
    try:
        from sqlalchemy import select

        from ..db import session_scope
        from ..universe.models import Asset

        with session_scope() as s:
            return {a.symbol: a.name for a in s.scalars(select(Asset).where(Asset.symbol.in_(symbols)))}
    except Exception:  # noqa: BLE001 - names are cosmetic
        return {}


class OptionsScanner:
    def __init__(self, settings: Settings, client: AlpacaOptionsClient | None = None,
                 use_live_chain: bool | None = None) -> None:
        self.settings = settings
        self.live = (settings.market_data_provider != "synthetic") if use_live_chain is None else use_live_chain
        self._client = client

    @property
    def client(self) -> AlpacaOptionsClient | None:
        if self._client is None and self.live:
            self._client = market_client(self.settings)
        return self._client

    def chain_for_atm(self, symbol: str, spot: float, today: date) -> list[OptionQuote]:
        client = self.client
        if client is None:
            return []
        return client.chain(symbol, expiration_gte=today + timedelta(days=ATM_DTE_RANGE[0]),
                            expiration_lte=today + timedelta(days=ATM_DTE_RANGE[1]),
                            strike_gte=spot * 0.93, strike_lte=spot * 1.07)

    def row(self, inputs: VolInputs, chain: list[OptionQuote] | None, today: date) -> dict:
        """One scanner row from the inputs and (in live mode) the chain."""
        spot = inputs.spot
        forecast = forecast_vol(inputs)
        iv_info = None
        if chain:
            iv_info = atm_iv_from_chain(chain, spot, today, inputs.rate, dividend_yield(inputs.symbol))
        if iv_info is not None:
            iv, iv_source = iv_info["iv"], "live chain"
        elif not self.live:
            iv, iv_source = modeled_atm_iv(inputs, forecast), "modeled (synthetic data)"
        elif inputs.implied is not None:
            # Live mode without a usable chain: the CBOE index is still a real
            # market quote, mapped to ATM with the skew model fitted to real SPY options.
            iv, iv_source = modeled_atm_iv(inputs), "volatility index (CBOE)"
        else:
            iv, iv_source = None, "unavailable"
        premium = (iv / forecast - 1.0) if iv and forecast else None
        signal, text = classify(premium)
        return {
            "symbol": inputs.symbol, "price": round(spot, 2),
            "atm_iv": None if iv is None else round(iv, 4), "iv_source": iv_source,
            "iv_expiry": iv_info["expiry"] if iv_info else None, "iv_dte": iv_info["dte"] if iv_info else None,
            "forecast_vol": None if forecast is None else round(forecast, 4),
            "forecast_model": "HAR-IV" if inputs.implied is not None else "HAR-RV",
            "realized_vol_21d": _r(realized_vol(inputs.bars, 21)),
            "premium": None if premium is None else round(premium, 4),
            "signal": signal, "signal_text": text,
        }

    def scan(self, refresh: bool = False, symbols: list[str] | None = None, top_n: int = len(LIQUID_OPTIONABLE)) -> dict:
        key = ("scan", self.settings.market_data_provider, tuple(symbols) if symbols else top_n)
        return _SCAN_CACHE.get_or_compute(key, lambda: self._scan(symbols or underlying_universe(self.settings, top_n)),
                                          refresh=refresh)  # type: ignore[return-value]

    def _scan(self, symbols: list[str]) -> dict:
        today = today_new_york()
        # Bars come from our DB-backed ingestion cache: sequential, because
        # SQLite allows one writer and the first call stores the history.
        inputs: dict[str, VolInputs] = {}
        skipped: list[dict] = []
        for sym in symbols:
            try:
                inputs[sym] = load_vol_inputs(sym, self.settings)
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not sink the scan
                skipped.append({"symbol": sym, "reason": str(exc)[:200]})
        # Chains are pure network calls: fetch them concurrently (bounded, so we
        # stay well inside Alpaca's rate limit of 200 requests/minute).
        chains: dict[str, list[OptionQuote]] = {}
        if self.live and self.client is not None:
            def fetch(sym: str) -> tuple[str, list[OptionQuote]]:
                try:
                    return sym, self.chain_for_atm(sym, inputs[sym].spot, today)
                except OptionsAPIError as exc:
                    log.info("no option chain for %s: %s", sym, exc)
                    return sym, []
            with ThreadPoolExecutor(max_workers=8) as pool:
                chains = dict(pool.map(fetch, list(inputs)))
        names = _names(list(inputs))
        rows = []
        for sym, inp in inputs.items():
            try:
                rows.append({**self.row(inp, chains.get(sym), today), "name": names.get(sym, "")})
            except Exception as exc:  # noqa: BLE001
                skipped.append({"symbol": sym, "reason": str(exc)[:200]})
        # Richest first: that's what a premium seller looks for; cheap at the bottom.
        rows.sort(key=lambda r: (r["premium"] is None, -(r["premium"] or 0.0)))
        ref = market_reference(self.settings)
        counts = {s: sum(r["signal"] == s for r in rows) for s in ("options rich", "fair", "options cheap", "no data")}
        return {
            "as_of": datetime.now(timezone.utc).isoformat(),
            "data_source": "synthetic" if not self.live else "live",
            "universe_size": len(symbols), "count": len(rows), "counts": counts,
            "rows": rows, "skipped": skipped,
            "thresholds": {"rich": RICH, "cheap": CHEAP},
            "market": {"vix": _r(ref["vix"]), "vix3m": _r(ref["vix3m"]),
                       "term_structure": _term_state(ref["vix"], ref["vix3m"])},
            "method": ("premium = ATM implied vol (~30-45 days) / HAR volatility forecast (next ~30 days) - 1. "
                       "Rich >= +10%, cheap <= -10%."),
            "notes": [
                "Implied volatility usually sits above the volatility that follows (the variance risk premium; "
                "Carr & Wu 2009), so most names read fair-to-rich most of the time.",
                "Rich is not the same as profitable: in our SPY/QQQ/IWM backtests, selling defined-risk spreads only "
                "when options were rich earned about 2.5%/yr after costs, mostly interest on idle cash.",
                *(["Synthetic market data: implied vols are modeled, not real quotes."] if not self.live else []),
            ],
        }


def _term_state(vix: float | None, vix3m: float | None) -> str | None:
    if vix is None or vix3m is None:
        return None
    return "contango (calm)" if vix <= vix3m else "inverted (stressed)"


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def clear_caches() -> None:
    _SCAN_CACHE.clear()
    _REFERENCE_CACHE.clear()
