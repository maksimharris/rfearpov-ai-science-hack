"""
src/llm/factory.py

Единая точка выбора реализации LLMClient по конфигурации (LLM_PROVIDER).
rag_core и api ДОЛЖНЫ получать клиент только через get_llm_client().

ТЗ v2, раздел 4.2: LLM_PROVIDER=yandex — значение по умолчанию (ключ уже
есть у пользователя). LLM_PROVIDER=mock остаётся доступен для тестов/CI/
локальной отладки без расхода токенов.
"""

from __future__ import annotations

from src.config import settings
from src.llm.client import LLMClient, MockLLMClient, YandexLLMClient

_SUPPORTED_REAL_PROVIDERS = {"yandex", "real"}


def get_llm_client() -> LLMClient:
    provider = (settings.llm_provider or "mock").strip().lower()

    if provider == "mock":
        return MockLLMClient()

    if provider in _SUPPORTED_REAL_PROVIDERS:
        return YandexLLMClient(
            api_key=settings.yandex_cloud_api_key,
            folder_id=settings.yandex_cloud_folder,
            model_name=settings.yandex_cloud_model,
            base_url=settings.yandex_base_url,
            temperature=settings.yandex_temperature,
            top_p=settings.yandex_top_p,
            max_retries=settings.yandex_max_retries,
            max_output_tokens_base=settings.yandex_max_output_tokens_base,
            max_output_tokens_per_hypothesis=settings.yandex_max_output_tokens_per_hypothesis,
        )

    raise ValueError(
        f"Неизвестное значение LLM_PROVIDER={provider!r}. Поддерживаются: "
        f"'mock' (по умолчанию для тестов/CI) или {sorted(_SUPPORTED_REAL_PROVIDERS)}."
    )
