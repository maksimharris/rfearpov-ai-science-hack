"""
tests/test_api.py

Быстрые тесты API, не требующие загрузки embedding-модели (импорт
src.api.main не триггерит инициализацию VectorStore/Embedder — она
ленивая, через Depends, и срабатывает только при реальном обращении к
/generate или /sources/upload, см. tests/test_embeddings_and_retrieval.py
для тестов полного пайплайна).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "mock"


def test_generate_requires_valid_body():
    response = client.post("/generate", json={})
    assert response.status_code == 422  # pydantic-валидация обязательных полей problem
