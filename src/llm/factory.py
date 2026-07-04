"""
src/llm/factory.py

Единая точка выбора реализации LLMClient по конфигурации (LLM_PROVIDER).
rag_core и api ДОЛЖНЫ получать клиент только через get_llm_client() —
это гарантирует, что реальный провайдер не может быть подключён "случайно"
в обход .env (раздел 4 ТЗ для Claude Code).
"""

from __future__ import annotations

from src.config import settings
from src.llm.client import LLMClient, MockLLMClient, YandexLLMClient

_SUPPORTED_REAL_PROVIDERS = {"yandex", "real", "anthropic"}


def get_llm_client() -> LLMClient:
    provider = (settings.llm_provider or "mock").strip().lower()

    if provider == "mock":
        return MockLLMClient()

    if provider in _SUPPORTED_REAL_PROVIDERS:
        # ВНИМАНИЕ: YandexLLMClient не реализован (раздел 4 ТЗ) — методы
        # бросают NotImplementedError. Мы намеренно НЕ делаем здесь никакого
        # сетевого вызова или проверки ключа: пользователь должен сначала
        # реализовать client.py (см. README → "Как подключить реальный LLM"),
        # прежде чем LLM_PROVIDER!=mock станет рабочим режимом.
        return YandexLLMClient(api_key=settings.yandex_api_key, model_name=settings.llm_model_name)

    raise ValueError(
        f"Неизвестное значение LLM_PROVIDER={provider!r}. Поддерживаются: "
        f"'mock' (по умолчанию) или {sorted(_SUPPORTED_REAL_PROVIDERS)}."
    )
