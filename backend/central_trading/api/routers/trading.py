from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...accounts.fees import effective_fee_pct, performance_fee
from ...accounts.models import User
from ...config import Settings
from ...engine_client import EngineError, EngineNotBuiltError
from ...accounts.tiers import get_tier
from ...ingestion.service import IngestionService
from ...ingestion.types import normalize_symbol
from ...sentiment.pipeline import SentimentPipeline
from ...signals.service import SignalService
from ...trading.models import BacktestRun, EquitySnapshot, OrderRecord, Strategy
from ...trading.service import TradingService
from ...trading.strategy import StrategySpec
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/trading", tags=["trading"])


class StrategyIn(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    name: str | None = Field(default=None, max_length=120)


class StrategyPatch(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    spec: StrategySpec | None = None


class StatusIn(BaseModel):
    status: Literal["active", "paused"]


class BacktestIn(BaseModel):
    years: int = Field(3, ge=1, le=10)
    capital: float = Field(100_000.0, ge=1_000, le=100_000_000)


def _strategy_out(s: Strategy, parser: str | None = None) -> dict:
    return {"id": s.id, "name": s.name, "prompt": s.prompt, "spec": s.spec, "status": s.status,
            "backtest_count": s.backtest_count, "created_at": s.created_at,
            "last_rebalanced_at": s.last_rebalanced_at, **({"parser": parser} if parser else {})}


def _order_out(o: OrderRecord) -> dict:
    return {"id": o.id, "symbol": o.symbol, "side": o.side, "qty": o.qty, "notional": round(o.notional, 2),
            "status": o.status, "reason": o.reason, "broker": o.broker, "created_at": o.created_at}


def _svc(db: Session, settings: Settings, user: User) -> TradingService:
    return TradingService(db, settings, user)


def _get(svc: TradingService, strategy_id: str) -> Strategy:
    try:
        return svc.get(strategy_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/strategies", status_code=201)
def create_strategy(body: StrategyIn, user: User = Depends(current_user), db: Session = Depends(db_session),
                    settings: Settings = Depends(settings_dep)):
    strategy, parser = _svc(db, settings, user).create(body.prompt, body.name)
    return _strategy_out(strategy, parser)


@router.get("/strategies")
def list_strategies(user: User = Depends(current_user), db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return [_strategy_out(s) for s in _svc(db, settings, user).list()]


@router.get("/strategies/{strategy_id}")
def get_strategy(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                 settings: Settings = Depends(settings_dep)):
    return _strategy_out(_get(_svc(db, settings, user), strategy_id))


@router.patch("/strategies/{strategy_id}")
def update_strategy(strategy_id: str, body: StrategyPatch, user: User = Depends(current_user),
                    db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    s = _get(svc, strategy_id)
    if body.name:
        s.name = body.name
    if body.spec:
        svc.update_spec(s, body.spec)
    return _strategy_out(s)


@router.delete("/strategies/{strategy_id}", status_code=204)
def delete_strategy(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                    settings: Settings = Depends(settings_dep)):
    db.delete(_get(_svc(db, settings, user), strategy_id))


@router.post("/strategies/{strategy_id}/status")
def set_status(strategy_id: str, body: StatusIn, user: User = Depends(current_user), db: Session = Depends(db_session),
               settings: Settings = Depends(settings_dep)):
    s = _get(_svc(db, settings, user), strategy_id)
    s.status = body.status
    return _strategy_out(s)


@router.post("/strategies/{strategy_id}/backtest")
def run_backtest(strategy_id: str, body: BacktestIn | None = None, user: User = Depends(current_user),
                 db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    body = body or BacktestIn()
    try:
        return svc.backtest(_get(svc, strategy_id), body.years, body.capital)
    except EngineNotBuiltError as exc:
        raise HTTPException(503, str(exc)) from exc
    except EngineError as exc:
        raise HTTPException(422, f"Backtest failed: {exc}") from exc


@router.get("/strategies/{strategy_id}/backtests")
def list_backtests(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                   settings: Settings = Depends(settings_dep)):
    _get(_svc(db, settings, user), strategy_id)
    runs = db.scalars(select(BacktestRun).where(BacktestRun.strategy_id == strategy_id).order_by(BacktestRun.created_at.desc()).limit(20))
    return [{"id": r.id, "created_at": r.created_at, "metrics": r.result["metrics"], "benchmark": r.result["benchmark"],
             "deflated_sharpe": r.result.get("deflated_sharpe"), "period": r.result.get("period")} for r in runs]


@router.get("/backtests/{run_id}")
def get_backtest(run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    run = db.get(BacktestRun, run_id)
    if run is None or run.user_id != user.id:
        raise HTTPException(404, "Backtest not found")
    return {**run.result, "id": run.id}


@router.post("/strategies/{strategy_id}/rebalance")
def rebalance(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
              settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    try:
        out = svc.rebalance(_get(svc, strategy_id))
    except EngineNotBuiltError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {**out, "orders": [_order_out(o) for o in out["orders"]]}


@router.get("/account")
def account(user: User = Depends(current_user), db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return _svc(db, settings, user).account_summary()


@router.get("/orders")
def orders(user: User = Depends(current_user), db: Session = Depends(db_session)):
    rows = db.scalars(select(OrderRecord).where(OrderRecord.user_id == user.id).order_by(OrderRecord.created_at.desc()).limit(100))
    return [_order_out(o) for o in rows]


@router.get("/market")
def market(symbol: str = Query(min_length=1, max_length=16), settings: Settings = Depends(settings_dep),
           user: User = Depends(current_user)):
    ingestion = IngestionService(settings)
    end = datetime.now(timezone.utc)
    bars = ingestion.get_bars(symbol, end - timedelta(days=120), end)
    if not bars:
        raise HTTPException(404, "No market data for this symbol")
    try:
        snapshot = SentimentPipeline(settings, ingestion).latest_snapshot(symbol)
    except Exception:  # news is optional
        snapshot = None
    return {"symbol": bars[-1].symbol, "last": bars[-1].close, "as_of": bars[-1].ts,
            "history": [{"date": b.ts.date().isoformat(), "close": b.close} for b in bars], "sentiment": snapshot}


@router.get("/predictions")
def predictions(symbols: str = Query(min_length=1, max_length=200, description="Comma-separated, e.g. AAPL,MSFT"),
                user: User = Depends(current_user), settings: Settings = Depends(settings_dep)):
    """The model's current call per symbol, what drove it, and its past accuracy."""
    if not get_tier(user.tier).ml_signals and not user.is_master:
        raise HTTPException(403, "AI predictions are included in Pro and Elite - upgrade to see them")
    wanted = list(dict.fromkeys(normalize_symbol(s) for s in symbols.split(",") if s.strip()))[:12]
    try:
        return SignalService(settings).predictions(wanted)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/fees")
def fees(user: User = Depends(current_user), db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    snaps = db.scalars(select(EquitySnapshot).where(EquitySnapshot.user_id == user.id).order_by(EquitySnapshot.created_at))
    preview = performance_fee([(s.equity, s.net_deposits) for s in snaps], effective_fee_pct(user, settings))
    return {"rate_pct": effective_fee_pct(user, settings), "enabled": settings.flag_performance_fee,
            "preview_fee": preview.fee, "profit_above_high_water_mark": preview.profit_above_hwm,
            "note": "Preview only - no fees are charged while performance fees are disabled."}
