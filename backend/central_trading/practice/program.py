"""The rule language for practice strategies: exactly what the user asked for.

A practice strategy is the user's own plan ("buy Apple, hold it, sell when it
peaks and starts to drop"). The LLM's only job is to translate the words
into this small, typed program. Deterministic code executes it, in
backtests and live, so the result is always the same, and the user confirms
a plain-English readback before anything runs. Anything that can't be
expressed exactly goes in ``unsupported`` instead of being guessed.

Semantics:

* A **leg** is one position: buy ``symbol`` when *all* ``entry`` triggers
  hold (no triggers = buy immediately), sell the whole position when *any*
  ``exit`` fires (no exits = hold until the user sells or edits the plan).
* Prices are daily closes in backtests and the latest trade price live.
* Long only. Practice strategies never short, borrow, or use leverage.

``sell_at_peak`` ("sell when it's at a peak and about to drop") is defined
mechanically so it's reproducible and testable. With k = 2 / 3 / 4 for
tight / normal / loose, it fires on the first of:

1. a **chandelier exit** (LeBeau): close <= highest close since entry
   - k x ATR(14). A pullback bigger than normal noise.
2. a **momentum rollover**: up at least 5% since entry, RSI(14) was >= 70
   (overbought) in the last 10 days, and the close is now below its
   10-day EMA. A stretched rally starting to turn.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PEAK_ATR_MULTIPLE = {"tight": 2.0, "normal": 3.0, "loose": 4.0}
PEAK_MIN_GAIN = 0.05
PEAK_RSI = 70.0
PEAK_RSI_LOOKBACK = 10
PEAK_EMA = 10


class Size(BaseModel):
    type: Literal["dollars", "percent_of_cash", "shares"]
    value: float = Field(gt=0)


class Trigger(BaseModel):
    """Entry condition. ``window`` defaults to 20 days where it applies."""

    type: Literal[
        "now",
        "price_at_or_below",
        "price_at_or_above",
        "drop_from_recent_high_pct",
        "rise_from_recent_low_pct",
        "on_or_after_date",
        "above_moving_average",
        "below_moving_average",
        "rsi_below",
        "rsi_above",
    ]
    value: float | None = None
    window: int | None = None
    date: str | None = None


class Exit(BaseModel):
    type: Literal[
        "take_profit_pct",
        "stop_loss_pct",
        "trailing_stop_pct",
        "sell_at_peak",
        "price_at_or_above",
        "price_at_or_below",
        "after_days",
        "on_or_after_date",
        "below_moving_average",
        "rsi_above",
    ]
    value: float | None = None
    window: int | None = None
    date: str | None = None
    sensitivity: Literal["tight", "normal", "loose"] | None = None


class Leg(BaseModel):
    symbol: str
    action: Literal["buy"] = "buy"
    size: Size
    entry: list[Trigger] = Field(default_factory=list)
    exits: list[Exit] = Field(default_factory=list)
    repeat: bool = False  # buy again after selling if the entry conditions recur

    @field_validator("symbol")
    @classmethod
    def _upper(cls, v: str) -> str:
        from ..ingestion.types import normalize_symbol

        return normalize_symbol(v)


class Program(BaseModel):
    asset_class: Literal["stocks", "crypto"]
    legs: list[Leg] = Field(min_length=1, max_length=20)
    readback: list[str] = Field(default_factory=list)  # plain English, one line per rule
    unsupported: list[str] = Field(default_factory=list)  # requests that can't be executed exactly
    assumptions: list[str] = Field(default_factory=list)  # defaults filled in


def peak_rule_text(sensitivity: str | None) -> str:
    k = PEAK_ATR_MULTIPLE[sensitivity or "normal"]
    return (f"sell when it turns down from its peak: a drop of {k:g}x its average daily range (ATR) below the highest "
            f"close since buying, or, after a gain of at least {PEAK_MIN_GAIN:.0%}, when an overbought rally "
            f"(RSI above {PEAK_RSI:g}) falls below its {PEAK_EMA}-day average")
