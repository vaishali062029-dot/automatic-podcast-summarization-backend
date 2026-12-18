"""LLM client interface and JSON extraction helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    data: dict[str, Any]
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient(Protocol):
    provider: str

    def generate_json(self, *, system: str, prompt: str, schema: dict[str, Any], max_output_tokens: int) -> LLMResponse:
        """Return the model's answer parsed as a JSON object conforming (as far as possible) to `schema`."""
        ...


class InvalidLLMOutput(Exception):
    pass


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences and leading/trailing prose."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise InvalidLLMOutput("The model did not return JSON.") from None
        try:
            value = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise InvalidLLMOutput(f"The model returned malformed JSON: {exc}") from None
    if not isinstance(value, dict):
        raise InvalidLLMOutput("The model returned JSON that is not an object.")
    return value
