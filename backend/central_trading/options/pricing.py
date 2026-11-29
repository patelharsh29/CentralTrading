"""Black-Scholes-Merton pricing, greeks, implied volatility, strike-by-delta.

References: Hull, *Options, Futures, and Other Derivatives* (ch. 15, 19);
Natenberg, *Option Volatility and Pricing* (ch. 6-7). European pricing is a
close approximation for the short-dated, out-of-the-money ETF options we
trade. Early exercise matters mainly for deep in-the-money puts, which a
managed spread closes well before expiry.

Conventions: ``T`` in years, ``r`` and ``q`` continuously compounded,
prices per share (multiply by 100 per contract).
"""

from __future__ import annotations

import math
import re
from datetime import date
from statistics import NormalDist

_N = NormalDist()


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    return (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))


def price(S: float, K: float, T: float, r: float, q: float, sigma: float, kind: str) -> float:
    """Option price per share. ``kind`` is "C" or "P"."""
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if kind == "C" else max(0.0, K - S)
    d1 = _d1(S, K, T, r, q, sigma)
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "C":
        return S * math.exp(-q * T) * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * math.exp(-q * T) * _cdf(-d1)


def delta(S: float, K: float, T: float, r: float, q: float, sigma: float, kind: str) -> float:
    if T <= 0 or sigma <= 0:
        itm = S > K if kind == "C" else S < K
        return (1.0 if kind == "C" else -1.0) if itm else 0.0
    d1 = _d1(S, K, T, r, q, sigma)
    return math.exp(-q * T) * (_cdf(d1) if kind == "C" else _cdf(d1) - 1.0)


def greeks(S: float, K: float, T: float, r: float, q: float, sigma: float, kind: str) -> dict:
    """Delta, gamma, vega (per 1 vol point), theta (per calendar day)."""
    if T <= 0 or sigma <= 0:
        return {"delta": delta(S, K, T, r, q, sigma, kind), "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    d1 = _d1(S, K, T, r, q, sigma)
    d2 = d1 - sigma * math.sqrt(T)
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    gamma = math.exp(-q * T) * pdf / (S * sigma * math.sqrt(T))
    vega = S * math.exp(-q * T) * pdf * math.sqrt(T) / 100.0
    common = -S * math.exp(-q * T) * pdf * sigma / (2 * math.sqrt(T))
    if kind == "C":
        theta = common - r * K * math.exp(-r * T) * _cdf(d2) + q * S * math.exp(-q * T) * _cdf(d1)
    else:
        theta = common + r * K * math.exp(-r * T) * _cdf(-d2) - q * S * math.exp(-q * T) * _cdf(-d1)
    return {"delta": delta(S, K, T, r, q, sigma, kind), "gamma": gamma, "vega": vega, "theta": theta / 365.0}


def implied_vol(value: float, S: float, K: float, T: float, r: float, q: float, kind: str,
                lo: float = 1e-4, hi: float = 5.0) -> float:
    """Volatility that reproduces ``value``; NaN if no volatility can (arbitrage bounds)."""
    if T <= 0 or value <= 0:
        return math.nan
    f = lambda s: price(S, K, T, r, q, s, kind) - value  # noqa: E731
    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0 or f_hi < 0:
        return math.nan
    for _ in range(100):  # bisection: monotone in sigma, robust, plenty fast here
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-7:
            break
    return 0.5 * (lo + hi)


def strike_for_delta(target: float, S: float, T: float, r: float, q: float, vol_at, kind: str,
                     step: float = 1.0) -> float:
    """Strike whose delta is ``target`` (e.g. -0.20 for a 20-delta put).

    ``vol_at(K)`` returns the implied vol for strike K (skew), so we iterate:
    solve the strike from the inverted delta formula at the current vol,
    re-read the vol at that strike, and repeat. Converges in a few steps.
    """
    K = S
    for _ in range(8):
        sigma = vol_at(K)
        x = target * math.exp(q * T)
        d1 = _N.inv_cdf(x) if kind == "C" else _N.inv_cdf(1.0 + x)
        K = S * math.exp(-d1 * sigma * math.sqrt(T) + (r - q + 0.5 * sigma * sigma) * T)
    return round(K / step) * step


def occ_symbol(root: str, expiry: date, kind: str, strike: float) -> str:
    """OCC symbol, e.g. SPY + 260116 + P + 00500000 for a $500 put expiring 2026-01-16."""
    return f"{root.upper()}{expiry:%y%m%d}{kind}{round(strike * 1000):08d}"


_OCC = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


def parse_occ(symbol: str) -> tuple[str, date, str, float]:
    m = _OCC.match(symbol)
    if not m:
        raise ValueError(f"not an OCC option symbol: {symbol}")
    yymmdd = m.group(2)
    expiry = date(2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:]))
    return m.group(1), expiry, m.group(3), int(m.group(4)) / 1000.0
