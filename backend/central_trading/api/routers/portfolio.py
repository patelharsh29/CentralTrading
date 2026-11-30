"""Live portfolio API: equity, positions, a real-time stream, history, and cash-out.

Any signed-in user (every plan can paper trade). The live stream uses the
same Server-Sent Events framing as chat:

    data: {"type": "activity", "order": {...}}          (each new order, as it happens)
    data: {"type": "tick", "ts": "...", ...summary}     (every ~3 s)
    data: {"type": "error", "message": "...", "fatal"}  (broker unreachable this tick)

Clients read it with ``fetch`` + a streaming body (web) or ``URLSession``
bytes (iOS), sending the usual ``Authorization: Bearer`` header.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...brokers import BrokerError
from ...config import Settings
from ...portfolio.service import STREAM_INTERVAL_SECONDS, PortfolioService, stream_events
from ..deps import current_user, current_user_id, db_session, settings_dep

router = APIRouter(prefix="/portfolio", tags=["portfolio"])


class CashOutIn(BaseModel):
    # An explicit flag, not just the POST: selling everything is one tap in
    # the app and must never be triggered by a stray or replayed request.
    confirm: bool = False


def _svc(db: Session, settings: Settings, user: User) -> PortfolioService:
    return PortfolioService(db, settings, user)


def _broker_error(exc: BrokerError) -> HTTPException:
    return HTTPException(502, f"Couldn't reach your broker: {exc}")


@router.get("/summary")
def summary(user: User = Depends(current_user), db: Session = Depends(db_session),
            settings: Settings = Depends(settings_dep)):
    try:
        return _svc(db, settings, user).summary()
    except BrokerError as exc:
        raise _broker_error(exc) from exc


@router.get("/stream")
def stream(interval: float = Query(STREAM_INTERVAL_SECONDS, ge=1.0, le=60.0),
           max_ticks: int | None = Query(None, ge=1, le=100_000, description="end the stream after N ticks"),
           user_id: str = Depends(current_user_id),
           settings: Settings = Depends(settings_dep)) -> StreamingResponse:
    # No request-scoped session at all: FastAPI would keep it -- and its pooled
    # connection -- until the client disconnects, so 15 open screens would pin
    # the whole pool. ``current_user_id`` checks the token with a connection it
    # returns immediately, and each tick opens (and promptly returns) its own.
    return StreamingResponse(stream_events(settings, user_id, interval=interval, max_ticks=max_ticks),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/history")
def history(range: str = Query("1D", pattern="^(1D|1W|1M|3M|1Y|ALL)$"),  # noqa: A002 - public query name
            user: User = Depends(current_user), db: Session = Depends(db_session),
            settings: Settings = Depends(settings_dep)):
    return _svc(db, settings, user).history(range)


@router.get("/activity")
def activity(limit: int = Query(50, ge=1, le=500), user: User = Depends(current_user),
             db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return {"orders": _svc(db, settings, user).activity(limit)}


@router.post("/cash-out")
def cash_out(body: CashOutIn, user: User = Depends(current_user), db: Session = Depends(db_session),
             settings: Settings = Depends(settings_dep)):
    if not body.confirm:
        raise HTTPException(400, 'Cash out sells every position. Send {"confirm": true} to go ahead.')
    try:
        return _svc(db, settings, user).cash_out()
    except BrokerError as exc:
        raise _broker_error(exc) from exc
