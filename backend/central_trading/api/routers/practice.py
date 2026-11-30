"""Practice strategies API: the user's own plan, compiled to exact rules, backtested and run.

    POST   /practice/compile          {instructions, asset_class} -> {program, readback, unsupported, assumptions, compiler}
    POST   /practice                  {instructions, asset_class, name?, program?} -> strategy
    GET    /practice?asset_class=     -> [strategy]
    GET    /practice/{id}             -> strategy + orders + live legs/totals
    POST   /practice/{id}/backtest    {years?: 1-5} -> backtest
    POST   /practice/{id}/start       -> strategy + orders placed on the first check + message
    POST   /practice/{id}/pause       -> strategy
    PUT    /practice/{id}/program     {program} -> strategy (+ notes)
    DELETE /practice/{id}

Any signed-in user can use practice strategies (they are the user's own
rules, not the ML models). The total number is limited by the plan's
``max_strategies`` unless the user is the master account.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...config import Settings
from ...practice.models import PracticeStrategy
from ...practice.service import PracticeService, order_json, strategy_json
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/practice", tags=["practice"])

AssetClassIn = Literal["stocks", "crypto"]


class CompileIn(BaseModel):
    instructions: str = Field(min_length=3, max_length=4000)
    asset_class: AssetClassIn


class CreateIn(CompileIn):
    name: str | None = Field(default=None, max_length=120)
    program: dict | None = None  # the reviewed program from /compile (optionally edited)


class BacktestIn(BaseModel):
    years: int = Field(3, ge=1, le=5)


class ProgramIn(BaseModel):
    program: dict


def _svc(db: Session, settings: Settings, user: User) -> PracticeService:
    return PracticeService(db, settings, user)


def _get(svc: PracticeService, strategy_id: str) -> PracticeStrategy:
    try:
        return svc.get(strategy_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/compile")
def compile_plan(body: CompileIn, user: User = Depends(current_user), db: Session = Depends(db_session),
                 settings: Settings = Depends(settings_dep)):
    return _svc(db, settings, user).compile(body.instructions, body.asset_class)


@router.post("", status_code=201)
def create_strategy(body: CreateIn, user: User = Depends(current_user), db: Session = Depends(db_session),
                    settings: Settings = Depends(settings_dep)):
    s = _svc(db, settings, user).create(body.instructions, body.asset_class, body.name, body.program)
    return strategy_json(s)


@router.get("")
def list_strategies(asset_class: AssetClassIn | None = Query(default=None), user: User = Depends(current_user),
                    db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return [strategy_json(s) for s in _svc(db, settings, user).list(asset_class)]


@router.get("/{strategy_id}")
def get_strategy(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                 settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    return svc.detail(_get(svc, strategy_id))


@router.post("/{strategy_id}/backtest")
def backtest(strategy_id: str, body: BacktestIn | None = None, user: User = Depends(current_user),
             db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    return svc.backtest(_get(svc, strategy_id), (body or BacktestIn()).years)


@router.post("/{strategy_id}/start")
def start(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
          settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    s = _get(svc, strategy_id)
    records, message = svc.start(s)
    return {**strategy_json(s), "orders": [order_json(o) for o in records], "message": message}


@router.post("/{strategy_id}/pause")
def pause(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
          settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    return strategy_json(svc.pause(_get(svc, strategy_id)))


@router.put("/{strategy_id}/program")
def update_program(strategy_id: str, body: ProgramIn, user: User = Depends(current_user),
                   db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    s, notes = svc.update_program(_get(svc, strategy_id), body.program)
    return {**strategy_json(s), "notes": notes}


@router.delete("/{strategy_id}", status_code=204)
def delete_strategy(strategy_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                    settings: Settings = Depends(settings_dep)):
    svc = _svc(db, settings, user)
    svc.delete(_get(svc, strategy_id))
    return Response(status_code=204)
