"""Any OpenAI-compatible chat-completions API (Groq, OpenAI, OpenRouter, local servers)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from app.core.config import Settings
from app.services.llm.base import InvalidLLMOutput, LLMResponse, extract_json_object
from app.services.retry import PermanentJobError, call_with_retries, error_from_response


class OpenAICompatibleClient:
    provider = "openai_compatible"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.openai_api_key:
            raise PermanentJobError("Summarization is not configured: OPENAI_API_KEY is missing on the server.")
        self.settings = settings
        self.model = settings.openai_model
        self._client = client or httpx.Client(timeout=httpx.Timeout(settings.http_timeout_seconds, connect=20))

    def generate_json(self, *, system: str, prompt: str, schema: dict[str, Any], max_output_tokens: int) -> LLMResponse:
        body = {
            "model": self.model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"{prompt}\n\nReturn only a JSON object matching this JSON Schema:\n{json.dumps(schema)}"},
            ],
        }

        def attempt() -> dict[str, Any]:
            response = self._client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json=body,
            )
            if response.status_code >= 400:
                raise error_from_response(f"LLM ({self.model})", response)
            return response.json()

        payload = call_with_retries(
            attempt, what=f"LLM {self.model}", max_attempts=self.settings.provider_max_retries,
            max_inline_wait=self.settings.provider_max_inline_wait_seconds,
        )
        choices = payload.get("choices") or []
        if not choices:
            raise InvalidLLMOutput("The model returned no choices.")
        if choices[0].get("finish_reason") == "length":
            raise InvalidLLMOutput("The summary was cut off (output token limit reached).")
        usage = payload.get("usage") or {}
        return LLMResponse(
            data=extract_json_object(choices[0]["message"].get("content") or ""),
            model=payload.get("model") or self.model,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )
