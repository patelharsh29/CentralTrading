"""Claude via the official Anthropic SDK.

Notes on the request shape (current Claude API):

* Thinking: current models think adaptively by default, so we don't send a
  ``thinking`` block; depth is controlled with ``output_config.effort``.
* Structured output: ``output_config.format`` with a JSON schema guarantees
  the first text block is valid JSON for that schema.
* Refusals: classifier declines arrive as HTTP 200 with
  ``stop_reason == "refusal"``. On models that support it we opt into
  server-side fallbacks (``fallbacks="default"``) so a declined request is
  retried on Anthropic's recommended fallback model inside the same call.
  We still check ``stop_reason`` because the whole chain can refuse.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import anthropic

from ..config import Settings
from ..providers import ProviderNotConfiguredError
from .base import LLMError, LLMMessage, LLMProvider, LLMRefusalError, LLMResponse, llm_registry

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Model families that accept server-side ``fallbacks="default"``.
_FALLBACK_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5", "claude-mythos-5")
# Older models that reject ``output_config.effort``.
_NO_EFFORT_PREFIXES = ("claude-3", "claude-haiku-4", "claude-sonnet-4-5", "claude-opus-4-1", "claude-opus-4-0")

REFUSAL_NOTICE = "I can't help with that request. Try rephrasing it, or ask something else."


@llm_registry.register("anthropic")
class AnthropicLLM(LLMProvider):
    name = "anthropic"

    def __init__(self, settings: Settings) -> None:
        if not settings.anthropic_api_key:
            raise ProviderNotConfiguredError("Set ANTHROPIC_API_KEY in .env")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key, max_retries=3)

    @staticmethod
    def _request(
        messages: list[LLMMessage], model: str, system: str | None, effort: str | None,
        max_tokens: int, response_format: dict | None = None,
    ) -> dict:
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if system:
            kwargs["system"] = system
        output_config: dict = {}
        if effort and not model.startswith(_NO_EFFORT_PREFIXES):
            output_config["effort"] = effort
        if response_format:
            output_config["format"] = response_format
        if output_config:
            kwargs["output_config"] = output_config
        if model.startswith(_FALLBACK_PREFIXES):
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def complete(self, messages, *, model, system=None, effort=None, max_tokens=16000) -> LLMResponse:
        try:
            msg = self._client.beta.messages.create(**self._request(messages, model, system, effort, max_tokens))
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API") from exc
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResponse(
            text=text if msg.stop_reason != "refusal" else REFUSAL_NOTICE,
            model=msg.model,
            stop_reason=msg.stop_reason,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
        )

    def stream(self, messages, *, model, system=None, effort=None, max_tokens=32000) -> Iterator[str]:
        try:
            with self._client.beta.messages.stream(**self._request(messages, model, system, effort, max_tokens)) as s:
                yield from s.text_stream
                final = s.get_final_message()
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API") from exc
        if final.stop_reason == "refusal":
            # Mid-stream refusal: tell the user instead of leaving a cut-off reply.
            yield f"\n\n{REFUSAL_NOTICE}"

    def complete_json(self, messages, *, schema, model, system=None, effort=None, max_tokens=16000) -> dict:
        fmt = {"type": "json_schema", "schema": schema}
        try:
            msg = self._client.beta.messages.create(
                **self._request(messages, model, system, effort, max_tokens, response_format=fmt)
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API") from exc
        if msg.stop_reason == "refusal":
            raise LLMRefusalError("model declined the structured request")
        if msg.stop_reason == "max_tokens":
            raise LLMError("structured output truncated (max_tokens)")
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("model returned invalid JSON") from exc
