"""LLM layer. ``get_llm()`` returns the provider named by ``LLM_PROVIDER``.

If the configured provider can't start (e.g. key missing), we log it and
use the offline mock so the rest of the product keeps working.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from ..config import get_settings
from ..providers import ProviderNotConfiguredError
from . import anthropic_provider, mock, openai_compatible  # noqa: F401  (registration)
from .base import (
    LLMError,
    LLMMessage,
    LLMNotAvailableError,
    LLMProvider,
    LLMRefusalError,
    LLMResponse,
    llm_registry,
)

log = logging.getLogger(__name__)


class BudgetedLLM(LLMProvider):
    """Caps paid LLM calls per UTC day across the whole process.

    Per-user chat limits stop one user from spending a lot; this stops a
    public beta with many sign-ups from running up the API bill. Once the
    day's budget is used, calls raise ``LLMNotAvailableError``, which every
    caller already handles (practice plans fall back to the rule compiler,
    chat replies with a clear message). Thread-safe: API requests run on a
    thread pool.
    """

    def __init__(self, inner: LLMProvider, daily_calls: int) -> None:
        import threading

        self.inner, self.daily_calls = inner, daily_calls
        self.name = getattr(inner, "name", "llm")
        self._lock, self._day, self._used = threading.Lock(), None, 0

    def _spend(self) -> None:
        from datetime import datetime, timezone

        with self._lock:
            today = datetime.now(timezone.utc).date()
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.daily_calls:
                raise LLMNotAvailableError("The AI assistant has reached today's usage budget for the beta; "
                                           "it resets at midnight UTC.")
            self._used += 1

    def complete(self, messages, **kw):
        self._spend()
        return self.inner.complete(messages, **kw)

    def stream(self, messages, **kw):
        self._spend()
        return self.inner.stream(messages, **kw)

    def complete_json(self, messages, **kw):
        self._spend()
        return self.inner.complete_json(messages, **kw)


@lru_cache
def get_llm() -> LLMProvider:
    settings = get_settings()
    try:
        llm = llm_registry.create(settings.llm_provider, settings)
    except ProviderNotConfiguredError as exc:
        log.warning("LLM provider %s not configured (%s); using offline mock", settings.llm_provider, exc)
        return llm_registry.create("mock", settings)
    if settings.llm_daily_call_limit:
        return BudgetedLLM(llm, settings.llm_daily_call_limit)
    return llm


__all__ = [
    "BudgetedLLM", "LLMError", "LLMMessage", "LLMNotAvailableError", "LLMProvider", "LLMRefusalError",
    "LLMResponse", "get_llm", "llm_registry",
]
