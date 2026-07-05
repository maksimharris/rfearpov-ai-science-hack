"""
tests/conftest.py

Автотесты ДОЛЖНЫ быть детерминированными и бесплатными независимо от того,
что стоит в LLM_PROVIDER в реальном .env разработчика/CI-машины (по
умолчанию приложения теперь LLM_PROVIDER=yandex, требует настоящего ключа
Yandex AI Studio - см. README/env.example). Поэтому здесь для ВСЕХ тестов,
которые идут через FastAPI-роуты (используют src.api.main.app), дефолтная
DI-зависимость llm_client_dependency принудительно подменяется на
MockLLMClient - это не влияет на тесты, которые конструируют MockLLMClient
или FakeVectorStore напрямую и вызывают rag_core.generate() в обход HTTP.
"""

from __future__ import annotations

import pytest

from src.api.dependencies import llm_client_dependency
from src.api.main import app
from src.llm.client import MockLLMClient


@pytest.fixture(autouse=True)
def _force_mock_llm_for_api_tests():
    app.dependency_overrides[llm_client_dependency] = lambda: MockLLMClient()
    yield
    app.dependency_overrides.pop(llm_client_dependency, None)
