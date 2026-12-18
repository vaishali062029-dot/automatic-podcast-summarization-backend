from app.core.config import Settings
from app.services.llm.base import InvalidLLMOutput, LLMClient, LLMResponse, extract_json_object


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai_compatible":
        from app.services.llm.openai_compat import OpenAICompatibleClient

        return OpenAICompatibleClient(settings)
    from app.services.llm.gemini import GeminiClient

    return GeminiClient(settings)


__all__ = ["InvalidLLMOutput", "LLMClient", "LLMResponse", "create_llm_client", "extract_json_object"]
