"""Google Gemini (REST generateContent) with JSON-schema structured output and a model fallback chain.

Docs: https://aistudio.google.com/docs/api-reference/generate-content
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from app.core.config import Settings
from app.services.llm.base import InvalidLLMOutput, LLMResponse, extract_json_object
from app.services.retry import PermanentJobError, ProviderError, call_with_retries, error_from_response

logger = logging.getLogger(__name__)


class GeminiClient:
    provider = "gemini"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.gemini_api_key:
            raise PermanentJobError("Summarization is not configured: GEMINI_API_KEY is missing on the server.")
        self.settings = settings
        self.models = settings.gemini_models
        self._client = client or httpx.Client(timeout=httpx.Timeout(settings.http_timeout_seconds, connect=20))
        self._schema_supported = True

    def _body(self, system: str, prompt: str, schema: dict[str, Any], max_output_tokens: int) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "temperature": self.settings.llm_temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        }
        user_text = prompt
        if self._schema_supported:
            generation_config["responseJsonSchema"] = schema
        else:
            user_text = f"{prompt}\n\nReturn JSON matching this JSON Schema:\n{json.dumps(schema)}"
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": generation_config,
        }

    def _call_model(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.settings.gemini_base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
        response = self._client.post(url, headers={"x-goog-api-key": self.settings.gemini_api_key or ""}, json=body)
        if response.status_code >= 400:
            raise error_from_response(f"Gemini ({model})", response)
        return response.json()

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> tuple[str, str | None]:
        candidates = payload.get("candidates") or []
        if not candidates:
            reason = (payload.get("promptFeedback") or {}).get("blockReason")
            raise InvalidLLMOutput(f"Gemini returned no candidates{f' (blocked: {reason})' if reason else ''}.")
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return text, cand.get("finishReason")

    def generate_json(self, *, system: str, prompt: str, schema: dict[str, Any], max_output_tokens: int) -> LLMResponse:
        last_error: Exception | None = None
        for model in self.models:
            try:
                return self._generate_with_model(model, system, prompt, schema, max_output_tokens)
            except ProviderError as exc:
                # Try the next model when this one is unavailable or its quota is exhausted.
                if exc.quota or exc.status == 404:
                    logger.warning("Gemini model %s unavailable (%s); trying fallback", model, exc)
                    last_error = exc
                    continue
                raise
        assert last_error is not None
        raise last_error

    def _generate_with_model(self, model: str, system: str, prompt: str, schema: dict[str, Any],
                             max_output_tokens: int) -> LLMResponse:
        def attempt() -> dict[str, Any]:
            try:
                return self._call_model(model, self._body(system, prompt, schema, max_output_tokens))
            except ProviderError as exc:
                lowered = str(exc).lower()
                if exc.status == 400 and self._schema_supported and ("schema" in lowered or "responsejsonschema" in lowered):
                    logger.info("Gemini rejected responseJsonSchema; retrying with schema in the prompt")
                    self._schema_supported = False
                    return self._call_model(model, self._body(system, prompt, schema, max_output_tokens))
                raise

        payload = call_with_retries(
            attempt, what=f"Gemini {model}", max_attempts=self.settings.provider_max_retries,
            max_inline_wait=self.settings.provider_max_inline_wait_seconds,
        )
        text, finish = self._extract_text(payload)
        if finish == "MAX_TOKENS":
            raise InvalidLLMOutput("The summary was cut off (output token limit reached).")
        usage = payload.get("usageMetadata") or {}
        return LLMResponse(
            data=extract_json_object(text),
            model=payload.get("modelVersion") or model,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )
