"""Implied-volatility skew model used to price options when we only know a
volatility *index* (VIX, VXN, RVX) rather than the full option chain.

Equity-index options have a pronounced skew: out-of-the-money puts trade
at higher implied vol than at-the-money options, and OTM calls slightly
lower (Gatheral, *The Volatility Surface*, 2006; Bennett, *Trading
Volatility*, 2014). Ignoring skew would badly misprice the 20-delta puts a
put-spread seller trades.

The model, with z = ln(K/S) / (atm * sqrt(T)) (distance in std devs):

    atm      = atm_ratio * index_level   (a VIX-type index is a variance-swap
                                          rate, which sits above ATM vol)
    put side:  iv = atm * (1 - put_slope * z)    for z < 0
    call side: iv = atm * (1 - call_slope * z)   for z > 0

Parameters are fitted to real SPY option prices (Alpaca historical bars)
by ``calibrate.py``. The defaults below are the fit from 4,520 daily prices
of 170 SPY puts and calls (Jan 2024 - Nov 2026): median implied-vol error
0.72 vol points, 90th percentile 2.35, median price error 11% per option
(errors largely cancel within a spread, since both legs move together).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SkewModel:
    atm_ratio: float = 0.82
    put_slope: float = 0.275
    call_slope: float = 0.10
    floor: float = 0.05

    def iv(self, index_vol: float, S: float, K: float, T: float) -> float:
        atm = max(self.floor, self.atm_ratio * index_vol)
        if T <= 0:
            return atm
        z = math.log(K / S) / (atm * math.sqrt(T))
        slope = self.put_slope if z < 0 else self.call_slope
        return min(3.0 * atm, max(self.floor, atm * (1.0 - slope * z)))
