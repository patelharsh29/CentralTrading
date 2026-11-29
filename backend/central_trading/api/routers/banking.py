"""Bank links and deposits/withdrawals into the user's brokerage account."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...accounts.security import encrypt_secret
from ...banking import get_banking
from ...brokers import BrokerError, PaperBroker
from ...config import Settings
from ...providers import ProviderNotConfiguredError
from ...trading.models import BankLink, Transfer
from ...trading.service import TradingService
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/banking", tags=["banking"])


class LinkIn(BaseModel):
    public_token: str = Field(min_length=4, max_length=512)


class TransferIn(BaseModel):
    bank_link_id: str
    direction: Literal["deposit", "withdraw"]
    amount: float = Field(gt=0, le=1_000_000)


def _require_flag(settings: Settings) -> None:
    if not settings.flag_bank_linking:
        raise HTTPException(403, "Bank linking is coming soon")


def _link_out(b: BankLink) -> dict:
    return {"id": b.id, "provider": b.provider, "institution": b.institution, "mask": b.mask, "created_at": b.created_at}


@router.post("/link-token")
def link_token(user: User = Depends(current_user), settings: Settings = Depends(settings_dep)):
    _require_flag(settings)
    banking = get_banking()
    return {"provider": banking.name, "link_token": banking.create_link_token(user.id)}


@router.post("/links", status_code=201)
def create_link(body: LinkIn, user: User = Depends(current_user), db: Session = Depends(db_session),
                settings: Settings = Depends(settings_dep)):
    _require_flag(settings)
    banking = get_banking()
    linked = banking.exchange(body.public_token)
    link = BankLink(user_id=user.id, provider=banking.name, institution=linked.institution, mask=linked.mask,
                    access_token=encrypt_secret(linked.access_token))
    db.add(link)
    db.flush()
    return _link_out(link)


@router.get("/links")
def list_links(user: User = Depends(current_user), db: Session = Depends(db_session)):
    return [_link_out(b) for b in db.scalars(select(BankLink).where(BankLink.user_id == user.id))]


@router.delete("/links/{link_id}", status_code=204)
def delete_link(link_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    link = db.get(BankLink, link_id)
    if link is None or link.user_id != user.id:
        raise HTTPException(404, "Bank link not found")
    db.delete(link)


@router.post("/transfers", status_code=201)
def transfer(body: TransferIn, user: User = Depends(current_user), db: Session = Depends(db_session),
             settings: Settings = Depends(settings_dep)):
    _require_flag(settings)
    link = db.get(BankLink, body.bank_link_id)
    if link is None or link.user_id != user.id:
        raise HTTPException(404, "Bank link not found")
    broker = TradingService(db, settings, user).broker()
    if not isinstance(broker, PaperBroker):
        raise ProviderNotConfiguredError(
            "Real transfers go bank -> your brokerage via the broker's ACH API (Alpaca Broker API or Plaid "
            "processor tokens); deposit directly with your broker for now")
    try:
        broker.adjust_cash(body.amount if body.direction == "deposit" else -body.amount)
    except BrokerError as exc:
        raise HTTPException(400, str(exc)) from exc
    t = Transfer(user_id=user.id, bank_link_id=link.id, direction=body.direction, amount=body.amount, status="completed")
    db.add(t)
    db.flush()
    return {"id": t.id, "direction": t.direction, "amount": t.amount, "status": t.status, "created_at": t.created_at}


@router.get("/transfers")
def list_transfers(user: User = Depends(current_user), db: Session = Depends(db_session)):
    rows = db.scalars(select(Transfer).where(Transfer.user_id == user.id).order_by(Transfer.created_at.desc()).limit(50))
    return [{"id": t.id, "direction": t.direction, "amount": t.amount, "status": t.status, "created_at": t.created_at} for t in rows]
