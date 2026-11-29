"""Chat orchestration: a general assistant that also knows the markets.

Two jobs:

1. **General-purpose assistant** (coding, writing, anything). The tier
   decides the model and reasoning effort (``LLM_MODEL_*`` / ``LLM_EFFORT_*``)
   plus a daily message allowance.
2. **Market awareness without tool plumbing.** When a message mentions
   tickers (``$NVDA``, ``BTC/USD``, or a well-known symbol), we fetch the
   latest price, 1-month move, and our time-decayed news sentiment with the
   top headlines, and prepend them to *that turn only* as clearly labelled
   context. This is retrieval-augmented generation that works the same with
   every LLM provider. History stays clean, and the system prompt stays
   byte-stable so it caches.

Chat never places trades. Execution only goes through the Trading API,
where deterministic risk checks apply.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.tiers import get_tier, model_for
from ..config import Settings
from ..db import session_scope
from ..ingestion.service import IngestionService
from ..ingestion.types import normalize_symbol
from ..llm import LLMError, LLMMessage, LLMProvider
from ..sentiment.pipeline import SentimentPipeline
from .models import ChatMessage, Conversation

log = logging.getLogger(__name__)

HISTORY_LIMIT = 40  # messages of context sent per turn

SYSTEM_PROMPT = """You are Central Trading's assistant: a capable general-purpose AI that helps with \
coding, writing, analysis, and everyday questions, with particular depth in markets, trading, and \
quantitative finance.

When the user asks about markets:
- Use any "Live market context" block provided with their message; it is fetched by Central Trading \
and is more current than your training data. Say when data is missing or stale.
- Explain reasoning, risks, and uncertainty plainly. Past performance and backtests do not guarantee \
future results; most active strategies underperform buy-and-hold after costs.
- You are not a licensed financial adviser and you don't know the user's full situation, so frame \
market views as education and analysis, not personal investment advice.
- You cannot place trades from chat. Strategies are created and run in the Trading tab, where \
automated risk limits apply.

Format answers in Markdown. Use fenced code blocks with a language tag for code."""

POPULAR_TICKERS = frozenset("""
AAPL MSFT NVDA AMZN GOOGL GOOG META TSLA AMD NFLX AVGO INTC JPM V MA BAC WMT KO PEP DIS COST ORCL CRM
ADBE QCOM IBM UBER SHOP PLTR COIN SPY QQQ IWM DIA TSM ASML MU ARM SMCI LLY UNH XOM CVX BA GS MS
""".split())
_TICKER = re.compile(r"\$([A-Za-z]{1,5}(?:/USD)?)\b|\b([A-Z]{2,5}/USD)\b|\b([A-Z]{2,5})\b")


class ChatLimitError(ValueError):
    status = 429


def extract_tickers(text: str, limit: int = 3) -> list[str]:
    found: list[str] = []
    for dollar, pair, bare in _TICKER.findall(text):
        symbol = dollar or pair or (bare if bare in POPULAR_TICKERS else "")
        if symbol:
            symbol = normalize_symbol(symbol)
            if symbol not in found:
                found.append(symbol)
    return found[:limit]


class ChatService:
    def __init__(self, db: Session, settings: Settings, llm: LLMProvider,
                 ingestion: IngestionService | None = None, sentiment: SentimentPipeline | None = None) -> None:
        self.db, self.settings, self.llm = db, settings, llm
        self.ingestion = ingestion or IngestionService(settings)
        self.sentiment = sentiment or SentimentPipeline(settings, self.ingestion)

    # -- limits ------------------------------------------------------------
    def usage_today(self, user: User) -> dict:
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        used = self.db.scalar(select(func.count()).select_from(ChatMessage).where(
            ChatMessage.user_id == user.id, ChatMessage.role == "user", ChatMessage.created_at >= midnight
        )) or 0
        return {"used": used, "limit": get_tier(user.tier).chat_messages_per_day}

    def _check_limit(self, user: User) -> None:
        usage = self.usage_today(user)
        if usage["limit"] is not None and usage["used"] >= usage["limit"] and not user.is_master:
            raise ChatLimitError(f"Daily limit of {usage['limit']} messages reached - upgrade for more")

    # -- context -----------------------------------------------------------
    def market_context(self, text: str) -> str | None:
        lines = []
        end = datetime.now(timezone.utc)
        for symbol in extract_tickers(text):
            try:
                bars = self.ingestion.get_bars(symbol, end - timedelta(days=40), end)
                if not bars:
                    continue
                last, month_ago = bars[-1], bars[max(0, len(bars) - 22)]
                line = (f"{symbol}: last close {last.close:,.2f} on {last.ts:%Y-%m-%d} "
                        f"({(last.close / month_ago.close - 1) * 100:+.1f}% over ~1 month)")
                try:
                    snap = self.sentiment.latest_snapshot(symbol, days=7)
                    line += f"; news sentiment {snap['sentiment']:+.2f} from {snap['articles']} recent articles"
                    for h in snap["headlines"][:3]:
                        line += f"\n  - {h['published_at'][:10]} {h['title']} ({h['source']})"
                except Exception as exc:  # sentiment is optional context
                    log.info("no sentiment for %s: %s", symbol, exc)
                lines.append(line)
            except Exception as exc:  # unknown symbol, provider down, not configured...
                log.info("no market data for %s: %s", symbol, exc)
        if not lines:
            return None
        return f"Live market context (retrieved by Central Trading at {end:%Y-%m-%d %H:%M} UTC):\n" + "\n".join(lines)

    # -- conversations -------------------------------------------------------
    def get_conversation(self, user: User, conversation_id: str) -> Conversation:
        conv = self.db.get(Conversation, conversation_id)
        if conv is None or conv.user_id != user.id:
            raise LookupError("Conversation not found")
        return conv

    def history(self, conv: Conversation) -> list[ChatMessage]:
        return list(self.db.scalars(
            select(ChatMessage).where(ChatMessage.conversation_id == conv.id).order_by(ChatMessage.created_at)
        ))

    def prepare_turn(self, user: User, conv: Conversation, content: str) -> tuple[list[LLMMessage], str, str]:
        """Store the user's message and build the request. Returns (messages, model, effort)."""
        self._check_limit(user)
        prior = self.history(conv)[-HISTORY_LIMIT:]
        self.db.add(ChatMessage(conversation_id=conv.id, user_id=user.id, role="user", content=content))
        if conv.title == "New chat":
            conv.title = (content.strip().splitlines() or ["New chat"])[0][:60]
        conv.updated_at = datetime.now(timezone.utc)
        context = self.market_context(content)
        latest = f"{context}\n\n---\n\n{content}" if context else content
        messages = [LLMMessage(m.role, m.content) for m in prior] + [LLMMessage("user", latest)]
        model, effort = model_for(user.tier, self.settings)
        return messages, model, effort

    def stream_reply(self, user_id: str, conversation_id: str, messages: list[LLMMessage],
                     model: str, effort: str) -> Iterator[str]:
        """Yield text deltas, then persist the full reply in its own transaction."""
        parts: list[str] = []
        try:
            for delta in self.llm.stream(messages, model=model, system=SYSTEM_PROMPT, effort=effort):
                parts.append(delta)
                yield delta
        except LLMError as exc:
            notice = f"\n\n_The model is unavailable right now ({exc}). Please try again._"
            parts.append(notice)
            yield notice
        with session_scope() as s:  # the request's session is already closed while streaming
            s.add(ChatMessage(conversation_id=conversation_id, user_id=user_id, role="assistant",
                              content="".join(parts), model=model))
