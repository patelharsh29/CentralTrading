"""Chat API. Replies stream as Server-Sent Events:

    data: {"type": "delta", "text": "..."}     (many)
    data: {"type": "done"}                      (once)
"""

from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...accounts.models import User
from ...chat.models import Conversation
from ...chat.service import ChatLimitError, ChatService
from ...config import Settings
from ...llm import get_llm
from ..deps import current_user, db_session, settings_dep

router = APIRouter(prefix="/chat", tags=["chat"])


class ConversationOut(BaseModel):
    id: str
    title: str
    updated_at: datetime


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime


class SendIn(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


def _service(db: Session, settings: Settings) -> ChatService:
    return ChatService(db, settings, get_llm())


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: User = Depends(current_user), db: Session = Depends(db_session)):
    rows = db.scalars(select(Conversation).where(Conversation.user_id == user.id).order_by(Conversation.updated_at.desc()))
    return [ConversationOut(id=c.id, title=c.title, updated_at=c.updated_at) for c in rows]


@router.post("/conversations", response_model=ConversationOut, status_code=201)
def create_conversation(user: User = Depends(current_user), db: Session = Depends(db_session)):
    conv = Conversation(user_id=user.id)
    db.add(conv)
    db.flush()
    return ConversationOut(id=conv.id, title=conv.title, updated_at=conv.updated_at)


@router.get("/conversations/{conversation_id}", response_model=list[MessageOut])
def get_messages(conversation_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                 settings: Settings = Depends(settings_dep)):
    svc = _service(db, settings)
    try:
        conv = svc.get_conversation(user, conversation_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return [MessageOut(id=m.id, role=m.role, content=m.content, created_at=m.created_at) for m in svc.history(conv)]


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, user: User = Depends(current_user), db: Session = Depends(db_session),
                        settings: Settings = Depends(settings_dep)):
    try:
        conv = _service(db, settings).get_conversation(user, conversation_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    db.delete(conv)


@router.get("/usage")
def usage(user: User = Depends(current_user), db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)):
    return _service(db, settings).usage_today(user)


@router.post("/conversations/{conversation_id}/messages")
def send_message(conversation_id: str, body: SendIn, user: User = Depends(current_user),
                 db: Session = Depends(db_session), settings: Settings = Depends(settings_dep)) -> StreamingResponse:
    svc = _service(db, settings)
    try:
        conv = svc.get_conversation(user, conversation_id)
        messages, model, effort = svc.prepare_turn(user, conv, body.content)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ChatLimitError as exc:
        raise HTTPException(429, str(exc)) from exc
    db.commit()  # persist the user's turn before streaming starts
    user_id, conv_id = user.id, conv.id
    # Give the DB connection back *now*: FastAPI would otherwise hold this
    # request's session until the stream ends (tens of seconds for a long
    # reply), and enough concurrent replies would empty the connection pool.
    # stream_reply opens its own short session to save the answer.
    db.close()

    def events():
        for delta in svc.stream_reply(user_id, conv_id, messages, model, effort):
            yield f"data: {json.dumps({'type': 'delta', 'text': delta})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
