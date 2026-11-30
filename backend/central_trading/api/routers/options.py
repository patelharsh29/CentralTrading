"""Options page API: scanner, outlook, chain, research, manual trades, positions.

Pro, Elite and the master account only: these are research tools on top of
the volatility model, and manual trades go to the user's own Alpaca account.
There is no options auto-trader; every response carries ``auto_trader``
saying so and why (see ``options/service.py``).
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...config import Settings
from ...options.service import OptionsService
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/options", tags=["options"])

OPTIONS_TIERS = ("pro", "beta", "elite")


def options_user(user: User = Depends(current_user)) -> User:
    if user.is_master or user.tier in OPTIONS_TIERS:
        return user
    raise HTTPException(403, "Options tools are part of the Pro and Elite plans")


def options_service(user: User = Depends(options_user), db: Session = Depends(db_session),
                    settings: Settings = Depends(settings_dep)) -> OptionsService:
    return OptionsService(db, settings, user)


class LegIn(BaseModel):
    symbol: str = Field(min_length=15, max_length=21, description="OCC contract symbol, e.g. SPY260116P00500000")
    side: Literal["buy", "sell"]
    ratio_qty: int = Field(1, ge=1, le=10)


class TradeIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=8, description="Underlying, e.g. SPY")
    legs: list[LegIn] = Field(min_length=1, max_length=4)
    qty: int = Field(ge=1, le=100, description="Number of spreads (or contracts for one leg)")
    # Net price per share. Multi-leg: positive = debit you pay, negative = credit
    # you receive (Alpaca's convention). Single leg: the positive option price.
    limit_price: float
    intent: Literal["open", "close"] = "open"


@router.get("/scan")
def scan(refresh: bool = False, signal: Literal["options rich", "fair", "options cheap", "no data"] | None = None,
         limit: int = Query(200, ge=1, le=500), svc: OptionsService = Depends(options_service)):
    return svc.scan(refresh=refresh, signal=signal, limit=limit)


@router.get("/outlook")
def outlook(symbol: str = Query(min_length=1, max_length=8), svc: OptionsService = Depends(options_service)):
    return svc.outlook(symbol)


@router.get("/chain")
def chain(symbol: str = Query(min_length=1, max_length=8), expiry: date | None = None,
          svc: OptionsService = Depends(options_service)):
    return svc.chain(symbol, expiry)


@router.get("/research")
def research(symbol: str = Query("SPY", min_length=1, max_length=8), svc: OptionsService = Depends(options_service)):
    return svc.research(symbol)


@router.post("/trade")
def trade(body: TradeIn, svc: OptionsService = Depends(options_service)):
    return svc.trade(body.symbol, [leg.model_dump() for leg in body.legs], body.qty, body.limit_price, body.intent)


@router.get("/positions")
def positions(svc: OptionsService = Depends(options_service)):
    return svc.positions()
