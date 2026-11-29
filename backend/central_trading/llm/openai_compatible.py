"""Any OpenAI-compatible chat-completions server.

This is the "bring a different or self-hosted model" seam: OpenAI itself,
or open-weights models (Llama, Mistral, Qwen) served by vLLM, Ollama,
Together, Fireworks, etc. all speak this protocol. Point
``OPENAI_COMPATIBLE_BASE_URL`` at the server, set ``LLM_PROVIDER`` and the
``LLM_MODEL_*`` names, and the whole product uses that model.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from ..config import Settings
from ..providers import ProviderNotConfiguredError
from .base import LLMError, LLMMessage, LLMProvider, LLMResponse, llm_registry


@llm_registry.register("openai_compatible")
class OpenAICompatibleLLM(LLMProvider):
    name = "openai_compatible"

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.openai_compatible_base_url:
            raise ProviderNotConfiguredError("Set OPENAI_COMPATIBLE_BASE_URL (and _API_KEY if required)")
        headers = {}
        if settings.openai_compatible_api_key:
            headers["Authorization"] = f"Bearer {settings.openai_compatible_api_key}"
        self._client = client or httpx.Client(
            base_url=settings.openai_compatible_base_url.rstrip("/"), headers=headers, timeout=120.0
        )

    @staticmethod
    def _messages(messages: list[LLMMessage], system: str | None) -> list[dict]:
        out = [{"role": "system", "content": system}] if system else []
        return out + [{"role": m.role, "content": m.content} for m in messages]

    def _post(self, body: dict) -> dict:
        resp = self._client.post("/chat/completions", json=body)
        if resp.status_code >= 400:
            raise LLMError(f"LLM server HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def complete(self, messages, *, model, system=None, effort=None, max_tokens=16000) -> LLMResponse:
        body = self._post({"model": model, "messages": self._messages(messages, system), "max_tokens": max_tokens})
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return LLMResponse(
            text=choice["message"].get("content") or "",
            model=body.get("model", model),
            stop_reason=choice.get("finish_reason"),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    def stream(self, messages, *, model, system=None, effort=None, max_tokens=32000) -> Iterator[str]:
        body = {"model": model, "messages": self._messages(messages, system), "max_tokens": max_tokens, "stream": True}
        with self._client.stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code >= 400:
                raise LLMError(f"LLM server HTTP {resp.status_code}")
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def complete_json(self, messages, *, schema, model, system=None, effort=None, max_tokens=16000) -> dict:
        body = self._post({
            "model": model,
            "messages": self._messages(messages, system),
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "output", "schema": schema, "strict": True}},
        })
        try:
            return json.loads(body["choices"][0]["message"]["content"])
        except (KeyError, json.JSONDecodeError) as exc:
            raise LLMError("model returned invalid JSON") from exc
