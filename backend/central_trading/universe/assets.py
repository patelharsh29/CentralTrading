"""The tradable-asset list: every US stock/ETF and every USD crypto pair.

Why a full asset list (and not a hand-picked watchlist): the auto-traders
are meant to consider the *whole* market and let liquidity and the models
decide what is worth holding. A curated list of 15 mega-caps silently
bakes in survivorship and familiarity bias (the stocks we already know are
the ones that already went up). Starting from everything the broker can
trade, then filtering mechanically by liquidity, is the standard
construction in the cross-sectional literature (e.g. Gu, Kelly & Xiu 2020
use the full CRSP universe; practitioners then cut by dollar volume so the
portfolio can actually be traded).

Sources:

* **Alpaca** ``GET /v2/assets?status=active&asset_class=us_equity|crypto``
  (https://docs.alpaca.markets/reference/get-v2-assets). One call returns
  ~12k equities; crypto returns a few dozen pairs. Refreshed at most daily
  (listings change slowly) and stored in the ``assets`` table, so every
  other request is a local DB read.
* **Synthetic** (tests, demos, offline dev): a built-in list of real tickers
  whose prices come from ``SyntheticMarketData``. Real names keep the UI
  believable; the prices are fake and labelled as such by the provider.

This module only knows how to *get* and *store* asset rows. Orchestration
(when to refresh, caching, scanning) lives in ``universe.service``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Literal

import httpx
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..config import Settings
from ..ingestion.market_data.base import MarketDataError
from ..ingestion.storage import upsert, utc
from ..providers import ProviderNotConfiguredError
from .models import Asset

log = logging.getLogger(__name__)

UniverseClass = Literal["stocks", "crypto"]
ASSET_CLASSES: tuple[str, ...] = ("stocks", "crypto")

# Alpaca's ``asset_class`` query values for our two classes.
_ALPACA_CLASS = {"stocks": "us_equity", "crypto": "crypto"}

# Exchanges Alpaca lists that we do not trade. OTC securities appear in the
# asset list but Alpaca does not route orders for most of them, and they are
# thin, wide-spread and poorly reported, which is exactly what a liquidity-
# screened universe exists to avoid.
_EXCLUDED_EXCHANGES = frozenset({"OTC"})

# Stablecoins are dollar proxies, not investments: holding USDT is holding
# cash with counterparty risk. They must also never reach a ranking model,
# because their near-zero volatility makes any vol-scaled signal (e.g.
# return / vol) explode on noise.
STABLECOINS = frozenset({"USDT", "USDC", "DAI", "PYUSD", "USDG", "TUSD", "BUSD", "FDUSD", "USDP", "GUSD"})


@dataclass(frozen=True, slots=True)
class AssetInfo:
    """Provider-neutral asset row (mirrors the ``assets`` table)."""

    symbol: str
    name: str
    asset_class: str  # stocks | crypto
    exchange: str = ""
    tradable: bool = True
    fractionable: bool = False
    shortable: bool = False
    options_enabled: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Parsing Alpaca's wire format
# ---------------------------------------------------------------------------
def parse_alpaca_asset(raw: dict, asset_class: str) -> AssetInfo | None:
    """Turn one Alpaca asset dict into an ``AssetInfo``, or ``None`` to skip it.

    Skipped (never fatal, the list is large and occasionally odd): rows
    without a symbol, non-tradable rows, OTC listings, crypto pairs not
    quoted in USD (``ETH/BTC`` would need a BTC balance to trade) and
    stablecoins (see ``STABLECOINS``).
    """
    if not isinstance(raw, dict):
        return None
    symbol = str(raw.get("symbol") or "").strip().upper()
    if not symbol or not raw.get("tradable", False):
        return None
    exchange = str(raw.get("exchange") or "").upper()
    if asset_class == "crypto":
        base, _, quote = symbol.partition("/")
        if quote != "USD" or not base or base in STABLECOINS:
            return None
    else:
        if exchange in _EXCLUDED_EXCHANGES or "/" in symbol:
            return None
    attributes = raw.get("attributes") or []
    return AssetInfo(
        symbol=symbol,
        name=str(raw.get("name") or symbol)[:255],
        asset_class=asset_class,
        exchange=exchange,
        tradable=True,
        fractionable=bool(raw.get("fractionable", False)),
        shortable=bool(raw.get("shortable", False)),
        # Alpaca flags optionable underlyings with the "has_options" attribute.
        options_enabled=asset_class == "stocks" and "has_options" in attributes,
    )


class AlpacaAssetsClient:
    """Thin client for Alpaca's asset list (trading API host, not the data host)."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.alpaca_configured and client is None:
            raise ProviderNotConfiguredError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env")
        self._client = client or httpx.Client(base_url=settings.alpaca_trading_url, timeout=60.0)
        self._client.headers.update({
            "APCA-API-KEY-ID": settings.alpaca_api_key or "",
            "APCA-API-SECRET-KEY": settings.alpaca_api_secret or "",
        })

    def list_assets(self, asset_class: str) -> list[AssetInfo]:
        resp = self._client.get(
            "/v2/assets", params={"status": "active", "asset_class": _ALPACA_CLASS[asset_class]}
        )
        if resp.status_code >= 400:
            raise MarketDataError(f"Alpaca {resp.status_code} on /v2/assets: {resp.text[:200]}")
        body = resp.json()
        if not isinstance(body, list):
            raise MarketDataError("Alpaca /v2/assets returned an unexpected payload")
        out: dict[str, AssetInfo] = {}
        for raw in body:
            info = parse_alpaca_asset(raw, asset_class)
            if info is not None:
                out[info.symbol] = info  # dedupe: last row wins
        return sorted(out.values(), key=lambda a: a.symbol)


# ---------------------------------------------------------------------------
# Synthetic universe (offline). Real tickers, fake prices.
# ---------------------------------------------------------------------------
# A spread across sectors, sizes and ETF types so the scanner, the models
# and the UI have realistic variety to work with. Includes the symbols the
# dev DB holds real history for (AAPL MSFT NVDA ... SPY) so demos line up.
SYNTHETIC_STOCKS: tuple[tuple[str, str], ...] = (
    # Broad-market and sector ETFs
    ("SPY", "SPDR S&P 500 ETF Trust"), ("QQQ", "Invesco QQQ Trust"), ("IWM", "iShares Russell 2000 ETF"),
    ("DIA", "SPDR Dow Jones Industrial Average ETF"), ("VTI", "Vanguard Total Stock Market ETF"),
    ("TLT", "iShares 20+ Year Treasury Bond ETF"), ("GLD", "SPDR Gold Shares"), ("XLF", "Financial Select Sector SPDR"),
    ("XLE", "Energy Select Sector SPDR"), ("XLK", "Technology Select Sector SPDR"), ("XLV", "Health Care Select Sector SPDR"),
    ("SMH", "VanEck Semiconductor ETF"), ("EEM", "iShares MSCI Emerging Markets ETF"), ("HYG", "iShares iBoxx High Yield Corporate Bond ETF"),
    # Technology and communication
    ("AAPL", "Apple Inc."), ("MSFT", "Microsoft Corporation"), ("NVDA", "NVIDIA Corporation"),
    ("GOOGL", "Alphabet Inc. Class A"), ("META", "Meta Platforms, Inc."), ("AMZN", "Amazon.com, Inc."),
    ("TSLA", "Tesla, Inc."), ("AVGO", "Broadcom Inc."), ("ORCL", "Oracle Corporation"), ("CRM", "Salesforce, Inc."),
    ("ADBE", "Adobe Inc."), ("AMD", "Advanced Micro Devices, Inc."), ("INTC", "Intel Corporation"),
    ("QCOM", "QUALCOMM Incorporated"), ("CSCO", "Cisco Systems, Inc."), ("IBM", "International Business Machines"),
    ("NFLX", "Netflix, Inc."), ("DIS", "The Walt Disney Company"), ("VZ", "Verizon Communications Inc."),
    ("T", "AT&T Inc."), ("UBER", "Uber Technologies, Inc."), ("SHOP", "Shopify Inc."), ("PLTR", "Palantir Technologies Inc."),
    ("MU", "Micron Technology, Inc."), ("NOW", "ServiceNow, Inc."), ("PYPL", "PayPal Holdings, Inc."),
    # Financials
    ("JPM", "JPMorgan Chase & Co."), ("BAC", "Bank of America Corporation"), ("WFC", "Wells Fargo & Company"),
    ("GS", "The Goldman Sachs Group, Inc."), ("MS", "Morgan Stanley"), ("V", "Visa Inc."), ("MA", "Mastercard Incorporated"),
    ("BRK.B", "Berkshire Hathaway Inc. Class B"), ("AXP", "American Express Company"), ("C", "Citigroup Inc."),
    # Health care
    ("UNH", "UnitedHealth Group Incorporated"), ("JNJ", "Johnson & Johnson"), ("LLY", "Eli Lilly and Company"),
    ("PFE", "Pfizer Inc."), ("MRK", "Merck & Co., Inc."), ("ABBV", "AbbVie Inc."), ("TMO", "Thermo Fisher Scientific Inc."),
    # Consumer
    ("WMT", "Walmart Inc."), ("KO", "The Coca-Cola Company"), ("PEP", "PepsiCo, Inc."), ("PG", "The Procter & Gamble Company"),
    ("COST", "Costco Wholesale Corporation"), ("HD", "The Home Depot, Inc."), ("MCD", "McDonald's Corporation"),
    ("NKE", "NIKE, Inc."), ("SBUX", "Starbucks Corporation"), ("TGT", "Target Corporation"),
    # Industrials, energy, materials, utilities
    ("BA", "The Boeing Company"), ("CAT", "Caterpillar Inc."), ("GE", "GE Aerospace"), ("HON", "Honeywell International Inc."),
    ("UPS", "United Parcel Service, Inc."), ("LMT", "Lockheed Martin Corporation"), ("DE", "Deere & Company"),
    ("XOM", "Exxon Mobil Corporation"), ("CVX", "Chevron Corporation"), ("COP", "ConocoPhillips"),
    ("LIN", "Linde plc"), ("FCX", "Freeport-McMoRan Inc."), ("NEE", "NextEra Energy, Inc."), ("DUK", "Duke Energy Corporation"),
)

SYNTHETIC_CRYPTO: tuple[tuple[str, str], ...] = (
    ("BTC/USD", "Bitcoin"), ("ETH/USD", "Ethereum"), ("SOL/USD", "Solana"), ("XRP/USD", "XRP"),
    ("DOGE/USD", "Dogecoin"), ("LTC/USD", "Litecoin"), ("AVAX/USD", "Avalanche"), ("LINK/USD", "Chainlink"),
    ("UNI/USD", "Uniswap"), ("AAVE/USD", "Aave"), ("BCH/USD", "Bitcoin Cash"), ("DOT/USD", "Polkadot"),
    ("SHIB/USD", "Shiba Inu"), ("PEPE/USD", "Pepe"), ("CRV/USD", "Curve DAO Token"),
)


def synthetic_assets(asset_class: str) -> list[AssetInfo]:
    """The offline universe. Every listed stock here is optionable in reality."""
    if asset_class == "crypto":
        return [AssetInfo(s, n, "crypto", "CRYPTO", True, True, False, False) for s, n in SYNTHETIC_CRYPTO]
    return [AssetInfo(s, n, "stocks", "NYSE", True, True, True, True) for s, n in SYNTHETIC_STOCKS]


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
class AssetRepository:
    """The only code that reads/writes the ``assets`` table."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_class(self, asset_class: str, assets: Iterable[AssetInfo]) -> int:
        """Upsert the fresh list and mark rows that vanished as not tradable.

        Delisted or halted symbols are kept (old orders and positions still
        reference them, and their history stays useful for survivorship-free
        backtests) but flagged so nothing new is bought.
        """
        now = datetime.now(timezone.utc)
        rows = [{**a.to_dict(), "updated_at": now} for a in assets]
        if rows:
            upsert(self.session, Asset, rows, keys=("symbol",),
                   update=("name", "asset_class", "exchange", "tradable", "fractionable", "shortable",
                           "options_enabled", "updated_at"))
        seen = {r["symbol"] for r in rows}
        stale = [s for s in self.session.scalars(
            select(Asset.symbol).where(Asset.asset_class == asset_class, Asset.tradable.is_(True))
        ) if s not in seen]
        for i in range(0, len(stale), 500):
            self.session.execute(
                update(Asset).where(Asset.symbol.in_(stale[i:i + 500])).values(tradable=False, updated_at=now)
            )
        return len(rows)

    def load_class(self, asset_class: str, tradable_only: bool = True) -> list[AssetInfo]:
        stmt = select(Asset).where(Asset.asset_class == asset_class)
        if tradable_only:
            stmt = stmt.where(Asset.tradable.is_(True))
        return [
            AssetInfo(a.symbol, a.name, a.asset_class, a.exchange, a.tradable, a.fractionable, a.shortable,
                      a.options_enabled)
            for a in self.session.scalars(stmt.order_by(Asset.symbol))
        ]

    def last_refreshed(self, asset_class: str) -> datetime | None:
        value = self.session.scalar(select(func.max(Asset.updated_at)).where(Asset.asset_class == asset_class))
        return utc(value) if value is not None else None
