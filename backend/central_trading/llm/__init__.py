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


@lru_cache
def get_llm() -> LLMProvider:
    settings = get_settings()
    try:
        return llm_registry.create(settings.llm_provider, settings)
    except ProviderNotConfiguredError as exc:
        log.warning("LLM provider %s not configured (%s); using offline mock", settings.llm_provider, exc)
        return llm_registry.create("mock", settings)


__all__ = [
    "LLMError", "LLMMessage", "LLMNotAvailableError", "LLMProvider", "LLMRefusalError",
    "LLMResponse", "get_llm", "llm_registry",
]
