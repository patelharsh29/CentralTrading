"""Natural-language prompt -> validated StrategySpec -> engine config.

The LLM's only job is *interpretation*: it turns "trade big tech
conservatively and react to bad news" into a typed spec. The spec is then
validated and clamped by pydantic, and mapped to engine rules by plain code.
The model never decides position sizes or bypasses risk limits.

Without an LLM configured, a keyword parser produces a reasonable spec, so
the product still works offline.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..config import Settings
from ..engine_client import EngineConfig
from ..ingestion.types import AssetClass, KNOWN_CRYPTO, asset_class_for, normalize_symbol
from ..llm import LLMError, LLMMessage, get_llm

log = logging.getLogger(__name__)

Style = Literal["prediction", "trend", "momentum", "mean_reversion", "breakout", "sentiment", "ml", "balanced"]
Risk = Literal["conservative", "moderate", "aggressive"]
Horizon = Literal["days", "weeks", "months"]

SECTORS = {
    "tech": ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN"],
    "semiconductor": ["NVDA", "AMD", "AVGO", "TSM", "QCOM", "INTC"],
    "bank": ["JPM", "BAC", "WFC", "GS", "MS", "C"],
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "health": ["LLY", "UNH", "JNJ", "PFE", "MRK", "ABBV"],
    "consumer": ["WMT", "COST", "KO", "PEP", "PG", "MCD"],
    "index": ["SPY", "QQQ", "IWM"],
    "crypto": ["BTC/USD", "ETH/USD", "SOL/USD"],
}


class StrategySpec(BaseModel):
    name: str = Field(max_length=80)
    summary: str = Field(max_length=600)
    symbols: list[str] = Field(min_length=1, max_length=12)
    style: Style = "prediction"
    risk_level: Risk = "moderate"
    horizon: Horizon = "weeks"
    use_sentiment: bool = True
    use_ml: bool = True
    # Stay mostly invested in stocks and let signals adjust around that core
    # (captures the equity risk premium; ignored for crypto-only strategies).
    long_bias: bool = True
    allow_short: bool = False
    max_drawdown_pct: float = Field(20.0, ge=5, le=50)
    # Trailing stops only suit short-term dip-buying; trend and prediction
    # strategies exit through their own signals (stops whipsaw them).
    stop_loss_atr: float = Field(0.0, ge=0, le=10)

    @field_validator("symbols")
    @classmethod
    def _clean_symbols(cls, v: list[str]) -> list[str]:
        out = []
        for s in v:
            sym = normalize_symbol(s)
            if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?|[A-Z]{2,6}/(USD|USDT|USDC)", sym) and sym not in out:
                out.append(sym)
        if not out:
            raise ValueError("no valid symbols")
        return out

    @property
    def asset_classes(self) -> set[AssetClass]:
        return {asset_class_for(s) for s in self.symbols}


_RULES_BY_STYLE: dict[tuple[str, str], list[str]] = {
    ("trend", "days"): ["ewmac:4:16", "ewmac:8:32"],
    ("trend", "weeks"): ["ewmac:8:32", "ewmac:16:64"],
    ("trend", "months"): ["ewmac:16:64", "ewmac:32:128", "tsmom:252"],
    ("momentum", "days"): ["tsmom:21", "tsmom:63"],
    ("momentum", "weeks"): ["tsmom:63", "tsmom:126"],
    ("momentum", "months"): ["tsmom:126", "tsmom:252"],
    ("mean_reversion", "days"): ["meanrev:10", "rsi2"],
    ("mean_reversion", "weeks"): ["meanrev:20", "rsi2"],
    ("mean_reversion", "months"): ["meanrev:40"],
    ("breakout", "days"): ["breakout:20"],
    ("breakout", "weeks"): ["breakout:40", "breakout:80"],
    ("breakout", "months"): ["breakout:80", "breakout:160"],
}
_VOL_TARGET = {"conservative": 0.10, "moderate": 0.15, "aggressive": 0.25}


# Backtests: after the kill switch trips, sit out about a month, then resume
# (models "a person reviewed it and restarted"). Live trading never resumes on
# its own; see TradingService.rebalance.
BACKTEST_HALT_BARS = 21


def engine_config(spec: StrategySpec, capital: float = 100_000.0, live: bool = False) -> EngineConfig:
    """Map a spec to engine rules and risk settings.

    ``prediction`` (the default) gives the ML prediction 3 votes against 1
    for trend and 1 for the long bias (+0.5 for news), so when predictions
    have proven skill they drive most of the position. When the skill gate
    is closed, the prediction rule casts no vote and the remaining rules
    share the decision.
    """
    horizon_trend = _RULES_BY_STYLE[("trend", spec.horizon)]
    if spec.style == "prediction":
        rules = ["external@3", horizon_trend[-1]]
    elif spec.style in ("trend", "momentum", "mean_reversion", "breakout"):
        rules = list(_RULES_BY_STYLE[(spec.style, spec.horizon)])
    elif spec.style == "sentiment":
        rules = ["sentiment@2", *horizon_trend]
    elif spec.style == "ml":
        rules = ["external@2", horizon_trend[0]]
    else:  # balanced: diversify across idea types (Carver)
        rules = [horizon_trend[-1], "tsmom:252", "breakout:40"]
    if spec.use_sentiment and not any(r.startswith("sentiment") for r in rules):
        rules.append("sentiment@0.5")
    if spec.use_ml and not any(r.startswith("external") for r in rules):
        rules.append("external")
    crypto_only = spec.asset_classes == {AssetClass.CRYPTO}
    if spec.long_bias and not crypto_only and spec.style != "mean_reversion":
        rules.append("hold@1")
    n = len(spec.symbols)
    per_name_cap = min(1.0, 2.0 / n) * (0.6 if spec.risk_level == "conservative" else 1.0)
    return EngineConfig(
        rules=rules, capital=capital, vol_target=_VOL_TARGET[spec.risk_level],
        periods_per_year=365.0 if crypto_only else 252.0, long_only=not spec.allow_short,
        max_position_weight=round(max(per_name_cap, 0.05), 4),
        slippage_bps=15.0 if AssetClass.CRYPTO in spec.asset_classes else 5.0,
        stop_atr_multiple=spec.stop_loss_atr,
        # Live: the engine's simulated drawdown says nothing about the real
        # account, so the kill switch there is account-based (TradingService).
        max_drawdown=0.0 if live else spec.max_drawdown_pct / 100.0,
        halt_bars=0 if live else BACKTEST_HALT_BARS,
    )


_SYSTEM = f"""You convert a user's description of a trading strategy into a structured specification \
for Central Trading's backtesting engine.

Rules:
- symbols: US-listed stock/ETF tickers (e.g. AAPL, SPY) or crypto pairs as BASE/USD (e.g. BTC/USD). \
If the user names a sector or theme instead of tickers, choose 3-6 liquid, representative names. \
Never more than 12.
- style: prediction (DEFAULT: trades mainly on the AI model's predictions from news and price \
patterns, plus trend and a long bias), trend (moving-average trend following), momentum \
(trailing-return momentum), mean_reversion (buy dips / fade extremes), breakout (channel breakouts), \
sentiment (trade on news sentiment), balanced (diversified mix of trend rules). Use prediction unless \
the user clearly asks for one of the others.
- risk_level: conservative / moderate / aggressive, from the user's tone. Default moderate.
- horizon: days / weeks / months, matching the intended holding period. Default weeks.
- use_sentiment: true unless the user explicitly wants pure price signals.
- use_ml: true unless the user explicitly wants no AI/ML predictions.
- long_bias: true for stock strategies unless the user wants market-neutral/short-biased trading or \
to sit in cash by default.
- allow_short: true only if the user explicitly asks to short or bet against assets.
- max_drawdown_pct: 5-50. Conservative ~10-15, moderate ~20, aggressive ~30.
- stop_loss_atr: trailing stop distance in ATRs. Use 0 (none) unless the style is mean_reversion \
(then 3) or the user explicitly asks for a stop loss (then 2-4).
- name: short and descriptive. summary: 1-3 plain-English sentences describing what the strategy \
will do and its main risk.
Known sector baskets you may use: {SECTORS}."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "summary": {"type": "string"},
        "symbols": {"type": "array", "items": {"type": "string"}},
        "style": {"type": "string", "enum": list(Style.__args__)},
        "risk_level": {"type": "string", "enum": list(Risk.__args__)},
        "horizon": {"type": "string", "enum": list(Horizon.__args__)},
        "use_sentiment": {"type": "boolean"},
        "use_ml": {"type": "boolean"},
        "long_bias": {"type": "boolean"},
        "allow_short": {"type": "boolean"},
        "max_drawdown_pct": {"type": "number"},
        "stop_loss_atr": {"type": "number"},
    },
    "required": ["name", "summary", "symbols", "style", "risk_level", "horizon", "use_sentiment",
                 "use_ml", "long_bias", "allow_short", "max_drawdown_pct", "stop_loss_atr"],
    "additionalProperties": False,
}


def _clamp_spec(raw: dict) -> StrategySpec:
    raw["max_drawdown_pct"] = min(50.0, max(5.0, float(raw.get("max_drawdown_pct", 20))))
    raw["stop_loss_atr"] = min(10.0, max(0.0, float(raw.get("stop_loss_atr", 0))))
    raw["symbols"] = raw.get("symbols", [])[:12]
    raw["name"] = str(raw.get("name", "Strategy"))[:80]
    raw["summary"] = str(raw.get("summary", ""))[:600]
    return StrategySpec(**raw)


def parse_with_rules(prompt: str) -> StrategySpec:
    text = prompt.lower()
    symbols = [normalize_symbol(s) for s in re.findall(r"\$?\b([A-Z]{2,5}(?:/USD)?)\b", prompt)
               if s.isupper() and s not in {"I", "AI", "ML", "CEO", "USA", "ETF", "USD"}]
    symbols += [f"{c}/USD" for c in KNOWN_CRYPTO if re.search(rf"\b{c.lower()}\b", text)]
    for sector, names in SECTORS.items():
        if sector in text or (sector == "crypto" and ("bitcoin" in text or "ethereum" in text)):
            symbols += names
    if "bitcoin" in text:
        symbols.append("BTC/USD")
    if "ethereum" in text:
        symbols.append("ETH/USD")
    style: Style = "prediction"
    for word, s in (("mean reversion", "mean_reversion"), ("dip", "mean_reversion"), ("revert", "mean_reversion"),
                    ("breakout", "breakout"), ("momentum", "momentum"), ("trend", "trend"),
                    ("news", "sentiment"), ("sentiment", "sentiment"), ("machine learning", "ml"), (" ml ", "ml")):
        if word in f" {text} ":
            style = s
            break
    risk: Risk = "conservative" if any(w in text for w in ("safe", "conservative", "low risk", "careful")) else \
        "aggressive" if any(w in text for w in ("aggressive", "high risk", "yolo", "max return")) else "moderate"
    horizon: Horizon = "days" if any(w in text for w in ("day", "short-term", "swing")) else \
        "months" if any(w in text for w in ("month", "long-term", "year")) else "weeks"
    spec = StrategySpec(
        name=f"{style.replace('_', ' ').title()} strategy", symbols=list(dict.fromkeys(symbols)) or ["SPY", "QQQ"],
        summary="Parsed without an LLM using keywords from your description.", style=style, risk_level=risk,
        horizon=horizon, use_sentiment="no news" not in text,
        use_ml=not any(w in text for w in ("no ai", "no ml", "without ai", "no predictions")),
        long_bias=not any(w in text for w in ("market neutral", "market-neutral", "cash by default")),
        allow_short="short" in text and "short-term" not in text,
        max_drawdown_pct={"conservative": 12.0, "moderate": 20.0, "aggressive": 30.0}[risk],
        stop_loss_atr=3.0 if style == "mean_reversion" or "stop loss" in text or "stop-loss" in text else 0.0,
    )
    return spec


def parse_strategy(prompt: str, settings: Settings) -> tuple[StrategySpec, str]:
    """Return (spec, parser) where parser is 'llm' or 'rules'."""
    try:
        raw = get_llm().complete_json(
            [LLMMessage("user", prompt)], schema=_SCHEMA, model=settings.llm_model_utility,
            system=_SYSTEM, effort=settings.llm_effort_utility, max_tokens=4000,
        )
        return _clamp_spec(raw), "llm"
    except (LLMError, ValueError) as exc:
        log.info("LLM strategy parsing unavailable (%s); using keyword parser", exc)
        return parse_with_rules(prompt), "rules"
