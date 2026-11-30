"""AI auto-traders API.

    GET   /auto                              -> [trader]   (the user's traders, valued live)
    GET   /auto/traders/{id}                 -> trader + recent orders
    PATCH /auto/traders/{id}    {settings}   -> trader
    POST  /auto/traders/{id}/pause|resume    -> trader
    POST  /auto/traders/{id}/stop            -> trader + orders + message (sells its holdings)
    POST  /auto/traders/{id}/rebalance       -> trader + orders + plan + message
    GET   /auto/{asset_class}/model          -> latest ModelRun picks + {running, stale, run_id, created_at}
    GET   /auto/{asset_class}/backtest       -> latest ModelRun backtest + the same metadata
    POST  /auto/{asset_class}/start {settings} -> trader + first rebalance

Picks, backtests and starting/resuming/rebalancing need a plan with ML
signals (Pro/Elite) or the master account: the auto-traders *are* the ML
models. Viewing, pausing and stopping an existing trader never do, so a
user who downgrades can always get out.

Model results are computed in a background thread when missing or older
than a day (``ModelService``); the endpoints answer immediately with the
latest stored run and ``running: true`` while a new one is being built.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...autotrader.models import AutoTrader
from ...autotrader.schemas import AutoTraderSettings
from ...autotrader.service import AutoTraderError, AutoTraderService, ModelService
from ...brokers import BrokerError
from ...config import Settings
from ...trading.models import OrderRecord
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/auto", tags=["auto-traders"])

AssetClassIn = Literal["stocks", "crypto"]
RECENT_ORDERS = 50


class SettingsIn(BaseModel):
    settings: AutoTraderSettings


def _svc(db: Session, settings: Settings, user: User) -> AutoTraderService:
    return AutoTraderService(db, settings, user)


def _http(exc: AutoTraderError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


def _get(svc: AutoTraderService, trader_id: str) -> AutoTrader:
    try:
        return svc.get(trader_id)
    except AutoTraderError as exc:
        raise _http(exc) from exc


def order_json(o: OrderRecord) -> dict:
    return {"id": o.id, "symbol": o.symbol, "side": o.side, "qty": o.qty, "notional": round(o.notional, 2),
            "price": round(o.notional / o.qty, 6) if o.qty else None, "status": o.status, "reason": o.reason,
            "broker": o.broker, "broker_order_id": o.broker_order_id,
            "created_at": o.created_at.isoformat() if o.created_at else None}


def _result_json(result: dict) -> dict:
    """A rebalance/stop result with OrderRecords serialised."""
    out = {k: v for k, v in result.items() if k not in ("orders", "trader")}
    out["orders"] = [order_json(o) for o in result.get("orders", [])]
    return out


def _require_ml(svc: AutoTraderService) -> None:
    try:
        svc.require_entitled()
    except AutoTraderError as exc:
        raise _http(exc) from exc


# -- traders (declared before /{asset_class}/... so "traders" is never read as an asset class) --
@router.get("")
def list_traders(user: User = Depends(current_user), db: Session = Depends(db_session),
                 settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    traders = svc.list()
    # One batched price call and one model read per asset class, not per trader.
    symbols = sorted({s for t in traders for s in (t.holdings or {})})
    try:
        prices = svc.universe.latest_prices(symbols) if symbols else {}
    except Exception:  # pricing outage: show the traders anyway, values as null
        prices = {}
    from ...autotrader.service import picks_by_symbol

    picks = {c: picks_by_symbol(ModelService.latest_run(c, db=db)) for c in {t.asset_class for t in traders}}
    return [svc.trader_json(t, prices=prices, picks=picks[t.asset_class]) for t in traders]


@router.get("/traders/{trader_id}")
def get_trader(trader_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
               settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    t = _get(svc, trader_id)
    orders = svc._orders(t.id)
    return {**svc.trader_json(t, orders=orders),
            "orders": [order_json(o) for o in reversed(orders[-RECENT_ORDERS:])]}


@router.patch("/traders/{trader_id}")
def update_trader(trader_id: str, body: SettingsIn, user: User = Depends(current_user),
                  db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    t = _get(svc, trader_id)
    try:
        svc.update_settings(t, body.settings)
    except AutoTraderError as exc:
        raise _http(exc) from exc
    return svc.trader_json(t)


@router.post("/traders/{trader_id}/{action}")
def trader_action(trader_id: str, action: Literal["pause", "resume", "stop", "rebalance"],
                  user: User = Depends(current_user), db: Session = Depends(db_session),
                  settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    t = _get(svc, trader_id)
    try:
        if action == "pause":
            return svc.trader_json(svc.pause(t))
        if action == "resume":
            return svc.trader_json(svc.resume(t))
        result = svc.stop(t) if action == "stop" else svc.rebalance(t)
    except AutoTraderError as exc:
        raise _http(exc) from exc
    except BrokerError as exc:
        raise HTTPException(502, f"Couldn't reach your broker: {exc}") from exc
    return {**svc.trader_json(t), **_result_json(result)}


# -- models -----------------------------------------------------------------------
@router.get("/{asset_class}/model")
def model(asset_class: AssetClassIn, user: User = Depends(current_user), db: Session = Depends(db_session),
          settings: Settings = Depends(settings_dep)):
    _require_ml(_svc(db, settings, user))
    return ModelService(settings).status(asset_class, "picks", db=db)


@router.get("/{asset_class}/backtest")
def backtest(asset_class: AssetClassIn, user: User = Depends(current_user), db: Session = Depends(db_session),
             settings: Settings = Depends(settings_dep)):
    _require_ml(_svc(db, settings, user))
    return ModelService(settings).status(asset_class, "backtest", db=db)


@router.post("/{asset_class}/start", status_code=201)
def start(asset_class: AssetClassIn, body: SettingsIn, user: User = Depends(current_user),
          db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    try:
        result = svc.start(asset_class, body.settings)
    except AutoTraderError as exc:
        raise _http(exc) from exc
    except BrokerError as exc:
        raise HTTPException(502, f"Couldn't reach your broker: {exc}") from exc
    return {**svc.trader_json(result["trader"]), **_result_json(result)}
