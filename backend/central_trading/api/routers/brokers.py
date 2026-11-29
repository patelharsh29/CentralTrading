"""Connect a user's own brokerage account (non-custodial)."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...accounts.security import encrypt_secret
from ...brokers import AlpacaBroker, BrokerError
from ...trading.models import BrokerConnection
from ..deps import current_user, db_session

router = APIRouter(prefix="/brokers", tags=["brokers"])


class ConnectionIn(BaseModel):
    provider: Literal["alpaca"] = "alpaca"
    api_key: str = Field(min_length=8, max_length=128)
    api_secret: str = Field(min_length=8, max_length=256)
    paper: bool = True


def _out(c: BrokerConnection) -> dict:
    return {"id": c.id, "provider": c.provider, "is_paper": c.is_paper, "label": c.label, "created_at": c.created_at}


@router.get("/connections")
def list_connections(user: User = Depends(current_user), db: Session = Depends(db_session)):
    return [_out(c) for c in db.scalars(select(BrokerConnection).where(BrokerConnection.user_id == user.id))]


@router.post("/connections", status_code=201)
def connect(body: ConnectionIn, user: User = Depends(current_user), db: Session = Depends(db_session)):
    try:  # validate the keys before storing them
        account = AlpacaBroker(body.api_key, body.api_secret, paper=body.paper).get_account()
    except BrokerError as exc:
        raise HTTPException(400, f"Could not connect: {exc}") from exc
    conn = BrokerConnection(
        user_id=user.id, provider=body.provider, is_paper=body.paper,
        credentials=encrypt_secret(json.dumps({"api_key": body.api_key, "api_secret": body.api_secret})),
        label=f"Alpaca {'paper' if body.paper else 'live'} (${account.equity:,.0f})",
    )
    db.add(conn)
    db.flush()
    return _out(conn)


@router.delete("/connections/{connection_id}", status_code=204)
def disconnect(connection_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)):
    conn = db.get(BrokerConnection, connection_id)
    if conn is None or conn.user_id != user.id:
        raise HTTPException(404, "Connection not found")
    db.delete(conn)
