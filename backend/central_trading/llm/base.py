"""LLM provider interface.

Three operations cover everything the product needs:

* ``complete``      - one-shot text (chat replies when not streaming)
* ``stream``        - token stream for the chat UI
* ``complete_json`` - schema-constrained JSON for internal structured tasks
                      (news scoring, prompt -> strategy parsing)

Callers pass the *model name* explicitly (it comes from settings: per tier,
or the utility model), so upgrading a tier to a bigger model, or pointing it
at a self-hosted model, is a config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from ..providers import ProviderRegistry


class LLMError(RuntimeError):
    pass


class LLMNotAvailableError(LLMError):
    """No real model is configured; callers fall back to deterministic logic."""


class LLMRefusalError(LLMError):
    """The model (and any fallback model) declined the request."""


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(
        self, messages: list[LLMMessage], *, model: str, system: str | None = None,
        effort: str | None = None, max_tokens: int = 16000,
    ) -> LLMResponse: ...

    @abstractmethod
    def stream(
        self, messages: list[LLMMessage], *, model: str, system: str | None = None,
        effort: str | None = None, max_tokens: int = 32000,
    ) -> Iterator[str]: ...

    @abstractmethod
    def complete_json(
        self, messages: list[LLMMessage], *, schema: dict, model: str, system: str | None = None,
        effort: str | None = None, max_tokens: int = 16000,
    ) -> dict: ...


llm_registry: ProviderRegistry[LLMProvider] = ProviderRegistry("LLM")
