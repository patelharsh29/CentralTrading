"""Markets: browse the whole stock and crypto market, with the AI's ranking.

``GET /markets/{stocks|crypto}`` is the big sortable table behind the
Stocks and Crypto pages: every tradable asset with price, today's change
and volume, joined with the latest model ranking (``score``/``rank``) so a
user can see where the AI places *anything* they look up, not just the
handful it holds. ``GET /markets/quote`` is the detail view (chart + the
model's pick and its drivers).

Any signed-in user may browse; the model columns are simply ``null`` until
the auto-trader model has run (it writes ``ModelRun`` rows).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from ...accounts.models import User
from ...config import Settings
from ...ingestion.market_data.base import MarketDataError
from ...universe.service import RANGES, UniverseService
from ..deps import current_user, settings_dep

router = APIRouter(prefix="/markets", tags=["markets"])

SortKey = Literal["dollar_volume", "change_pct", "price", "volume", "score", "symbol"]


def _svc(settings: Settings) -> UniverseService:
    return UniverseService(settings)


# Declared before ``/{asset_class}`` so "quote" is never parsed as an asset class.
@router.get("/quote")
def quote(symbol: str = Query(min_length=1, max_length=24),
          range: str = Query("1D", max_length=4, description="1D | 1W | 1M | 1Y | 5Y"),  # noqa: A002 - API name
          _user: User = Depends(current_user), settings: Settings = Depends(settings_dep)):
    if range.upper() not in RANGES:
        raise HTTPException(422, f"range must be one of {', '.join(RANGES)}")
    try:
        return _svc(settings).quote(symbol, range.upper())
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(502, f"Market data unavailable: {exc}") from exc


@router.get("/{asset_class}")
def market(asset_class: Literal["stocks", "crypto"],
           q: str | None = Query(None, max_length=64, description="filter by symbol or name"),
           sort: SortKey = "dollar_volume",
           dir: Literal["desc", "asc"] = "desc",  # noqa: A002 - public API name
           limit: int = Query(100, ge=1, le=1000),
           offset: int = Query(0, ge=0),
           optionable: bool = Query(False, description="only stocks with listed options"),
           _user: User = Depends(current_user), settings: Settings = Depends(settings_dep)):
    svc = _svc(settings)
    try:
        result = svc.scan_result(asset_class, allow_stale=True)
    except MarketDataError as exc:
        raise HTTPException(502, f"Market data unavailable: {exc}") from exc
    picks = svc.latest_picks(asset_class)
    rows = result.rows
    for r in rows:
        pick = picks.get(r["symbol"])
        r["score"] = pick.get("score") if pick else None
        r["rank"] = pick.get("rank") if pick else None
    if optionable:
        rows = [r for r in rows if r["options_enabled"]]
    needle = (q or "").strip().upper()
    if needle:
        rows = [r for r in rows if needle in r["symbol"].upper() or needle in (r["name"] or "").upper()]
    rows = _sorted(rows, sort, descending=dir == "desc")
    if needle:
        # Typing "AAPL" should put Apple first whatever the sort column says.
        rows.sort(key=lambda r: 0 if r["symbol"].upper() in (needle, f"{needle}/USD") else 1)
    return {
        "as_of": result.as_of.isoformat(),
        "asset_class": asset_class,
        "total": len(rows),
        "model_ranked": bool(picks),
        "rows": rows[offset:offset + limit],
    }


def _sorted(rows: list[dict], key: str, descending: bool) -> list[dict]:
    """Sort with missing values (no quote change / not ranked) always at the end."""
    if key == "symbol":
        return sorted(rows, key=lambda r: r["symbol"], reverse=descending)
    present = [r for r in rows if r.get(key) is not None]
    missing = [r for r in rows if r.get(key) is None]
    # Symbol as a stable tiebreak keeps pagination deterministic between requests.
    present.sort(key=lambda r: r["symbol"])
    present.sort(key=lambda r: r[key], reverse=descending)
    return present + missing

