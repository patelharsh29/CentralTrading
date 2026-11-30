"""Strategy chat API: talk to a running practice strategy or auto-trader.

    POST /strategy-chat/{target_type}/{target_id}/messages   {content}
         -> {"messages": [...], "reply": str, "proposal": {...} | null}
    GET  /strategy-chat/{target_type}/{target_id}/messages
         -> {"messages": [...]}                 (each message embeds its proposal, if any)
    POST /strategy-chat/proposals/{id}/apply    -> {"applied": true, "target": <practice strategy | auto-trader>}
    POST /strategy-chat/proposals/{id}/dismiss  -> {"dismissed": true, "proposal": {...}}

``target_type`` is ``practice`` or ``auto``; the target must belong to the
signed-in user (otherwise 404, so ids of other users' strategies don't
leak). Replies are returned whole rather than streamed: a turn is a single
structured-output call whose JSON (reply + proposal) only makes sense once
complete. Changes are never applied by sending a message; only ``apply``
changes anything.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...config import Settings
from ...llm import get_llm
from ...strategy_chat.service import MAX_CONTENT, StrategyChatError, StrategyChatService
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/strategy-chat", tags=["strategy-chat"])

TargetType = Literal["practice", "auto"]


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_CONTENT)


def _svc(db: Session, settings: Settings, user: User) -> StrategyChatService:
    return StrategyChatService(db, settings, user, llm=get_llm())


def _call(fn, *args):
    """Run a service call, translating domain errors to HTTP errors with readable messages."""
    try:
        return fn(*args)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except StrategyChatError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.get("/{target_type}/{target_id}/messages")
def get_messages(target_type: TargetType, target_id: str, user: User = Depends(current_user),
                 db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return {"messages": _call(_svc(db, settings, user).history, target_type, target_id)}


@router.post("/{target_type}/{target_id}/messages")
def send_message(target_type: TargetType, target_id: str, body: MessageIn, user: User = Depends(current_user),
                 db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return _call(_svc(db, settings, user).send, target_type, target_id, body.content)


@router.post("/proposals/{proposal_id}/apply")
def apply_proposal(proposal_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                   settings: Settings = Depends(settings_dep)):
    return _call(_svc(db, settings, user).apply, proposal_id)


@router.post("/proposals/{proposal_id}/dismiss")
def dismiss_proposal(proposal_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                     settings: Settings = Depends(settings_dep)):
    return _call(_svc(db, settings, user).dismiss, proposal_id)
