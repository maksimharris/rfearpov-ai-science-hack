"""
tests/test_api.py

Быстрые тесты API, не требующие загрузки embedding-модели (импорт
src.api.main не триггерит инициализацию VectorStore/Embedder - она
ленивая, через Depends, и срабатывает только при реальном обращении к
/generate или /sources/upload, см. tests/test_embeddings_and_retrieval.py
для тестов полного пайплайна). llm_client_dependency подменяется на
MockLLMClient автоматически через tests/conftest.py.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_ok():
    # /health отдаёт settings.llm_provider напрямую (не через DI), поэтому
    # значение зависит от .env окружения, в котором гоняются тесты (по
    # умолчанию приложения теперь "yandex" - см. README) - здесь важно
    # только то, что эндпоинт жив и возвращает один из поддерживаемых
    # провайдеров, а не хардкодить конкретное значение.
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] in ("mock", "yandex", "real")


def test_generate_requires_valid_body():
    response = client.post("/generate", json={})
    assert response.status_code == 422  # pydantic-валидация обязательных полей problem
