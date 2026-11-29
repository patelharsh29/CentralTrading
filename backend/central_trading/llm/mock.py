"""Offline stand-in used by tests and by deployments with no LLM key.

Chat gets an honest canned reply. Structured requests raise
``LLMNotAvailableError`` so that callers (news scoring, strategy parsing)
switch to their deterministic rule-based paths instead of receiving
made-up JSON.
"""

from __future__ import annotations

from collections.abc import Iterator

from ..config import Settings
from .base import LLMNotAvailableError, LLMProvider, LLMResponse, llm_registry


@llm_registry.register("mock")
class MockLLM(LLMProvider):
    name = "mock"

    def __init__(self, settings: Settings | None = None) -> None:
        pass

    @staticmethod
    def _reply(messages) -> str:
        last = messages[-1].content if messages else ""
        return (
            "(offline mode) No language model is configured, so this is a placeholder reply. "
            f'You said: "{last[:200]}". Set LLM_PROVIDER and its API key to enable real answers.'
        )

    def complete(self, messages, *, model, system=None, effort=None, max_tokens=16000) -> LLMResponse:
        text = self._reply(messages)
        return LLMResponse(text=text, model="mock", stop_reason="end_turn", output_tokens=len(text.split()))

    def stream(self, messages, *, model, system=None, effort=None, max_tokens=32000) -> Iterator[str]:
        for word in self._reply(messages).split(" "):
            yield word + " "

    def complete_json(self, messages, *, schema, model, system=None, effort=None, max_tokens=16000) -> dict:
        raise LLMNotAvailableError("no LLM configured")
