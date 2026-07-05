"""
tests/test_api_full_flow.py

Сквозной API-тест (ТЗ v2, обязательная локальная проверка перед деплоем):
проходит по HTTP-слою FastAPI (сериализация запросов/ответов, dependency
injection, роуты) весь пользовательский сценарий - генерация с недостатком
источников -> явный выбор пользователя (спекулятивная версия) -> генерация
с достаточными источниками -> мгновенный пересчёт ранжирования (/rerank)
без вызова LLM -> фидбэк эксперта -> проверка, что trust_weight источника
реально меняется (ТЗ v2, требование: "trust_weight актуально влияет на
будущий retrieval, это тестируемо") -> лог метрик.

VectorStore подменяется фейком через dependency_overrides - реальная
embedding-модель (sentence-transformers/Chroma) для этого теста не нужна,
т.к. проверяется API-слой и оркестрация, а не качество эмбеддингов (это
отдельно проверяется tests/test_embeddings_and_retrieval.py с
RUN_SLOW_TESTS=1).
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from models.schemas import Source, SourceType
from src.api.dependencies import storage_dependency, vector_store_dependency
from src.api.main import app
from src.retrieval.vector_store import RetrievedChunk
from src.storage.db import Storage


class FakeVectorStore:
    def __init__(self, chunks=None):
        self._chunks = chunks or []
        self.added_chunks = []

    def query_multi(self, query_texts, top_k_per_query, trust_weights=None):
        return self._chunks

    def add_chunks(self, chunks):
        self.added_chunks.extend(chunks)


@pytest.fixture()
def client(tmp_path):
    storage = Storage(db_path=str(tmp_path / "api_flow_test.db"))
    fake_vs = FakeVectorStore([])

    app.dependency_overrides[storage_dependency] = lambda: storage
    app.dependency_overrides[vector_store_dependency] = lambda: fake_vs

    test_client = TestClient(app)
    test_client._storage = storage  # доступ из тестов
    test_client._vector_store = fake_vs
    yield test_client

    app.dependency_overrides.clear()


PROBLEM_PAYLOAD = {
    "raw_text": "Нужно повысить жаропрочность никелевого сплава на 15%",
    "target_property": "жаропрочность",
    "target_object": "никелевый сплав",
    "direction": "increase",
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    # /health отдаёт settings.llm_provider напрямую (не через DI-override
    # conftest.py) - значение зависит от .env, поэтому не хардкодим "mock".
    assert r.json()["llm_provider"] in ("mock", "yandex", "real")


def test_insufficient_then_speculative_choice_flow(client):
    # 1. Без источников -> insufficient, явный выбор пользователя нужен
    r = client.post("/generate", json={"problem": PROBLEM_PAYLOAD, "top_k_hypotheses": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["sufficient_sources"] is False
    assert body["hypotheses"] == []
    assert body["warnings"]

    # 2. Пользователь явно выбирает спекулятивную версию
    r = client.post(
        "/generate",
        json={"problem": PROBLEM_PAYLOAD, "top_k_hypotheses": 3, "allow_speculative": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sufficient_sources"] is False
    assert len(body["hypotheses"]) >= 3
    for h in body["hypotheses"]:
        assert h["hypothesis_type"] == "speculative"
        assert h["cited_source_ids"] == []


def test_sufficient_sources_full_flow_with_rerank_and_feedback(client):
    source = Source(title="Патент №1", source_type=SourceType.patent, language="ru", trust_weight=0.8)
    client._storage.save_source(source)
    client._vector_store._chunks = [
        RetrievedChunk(
            chunk_id=uuid4(), source_id=source.id, chunk_index=0,
            text="Рутений повышает жаропрочность никелевых сплавов",
            distance=0.1, relevance_score=0.9,
        ),
        RetrievedChunk(
            chunk_id=uuid4(), source_id=source.id, chunk_index=1,
            text="Легирование бором упрочняет границы зёрен",
            distance=0.15, relevance_score=0.85,
        ),
    ]

    r = client.post("/generate", json={"problem": PROBLEM_PAYLOAD, "top_k_hypotheses": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["sufficient_sources"] is True
    assert len(body["hypotheses"]) >= 3
    assert body["domain_description"]
    assert body["assumptions_and_context"]
    for h in body["hypotheses"]:
        assert h["cited_source_ids"], "evidence_based гипотеза обязана цитировать источник"
        assert 2 <= len(h["verification_plan"]) <= 4

    original_order = [h["id"] for h in body["hypotheses"]]

    # --- Мгновенный пересчёт ранжирования без вызова LLM (требование 7) ---
    inverted_weights = {"novelty": 0.15, "business_impact": 0.20, "feasibility": 0.25, "risk": 0.40}
    r = client.post(
        "/rerank",
        json={"hypotheses": body["hypotheses"], "weights": inverted_weights},
    )
    assert r.status_code == 200
    reranked = r.json()
    assert len(reranked) == len(body["hypotheses"])
    scores = [h["final_rank_score"] for h in reranked]
    assert scores == sorted(scores, reverse=True)
    assert {h["id"] for h in reranked} == set(original_order)

    # --- Фидбэк эксперта реально меняет trust_weight источника (testable) ---
    hyp_id = body["hypotheses"][0]["id"]
    before = client._storage.get_source(source.id).trust_weight

    r = client.post(
        "/feedback",
        json={"hypothesis_id": hyp_id, "status": "confirmed", "comment": "Подтверждено экспериментом"},
    )
    assert r.status_code == 200
    assert r.json()["feedback_status"] == "confirmed"

    after = client._storage.get_source(source.id).trust_weight
    assert after > before, "trust_weight источника должен вырасти после confirmed-фидбэка"

    # --- Метрики залогированы и доступны через API ---
    r = client.get("/metrics/log")
    assert r.status_code == 200
    assert len(r.json()) >= 1


def test_upload_source_auto_detects_language_and_chunks(client):
    """Реальные ingestion/chunking.py + ingestion/parsers.py (детект языка),
    только vector_store.add_chunks замокан - не нужна embedding-модель."""
    content = (
        "Ниобий образует дисперсные карбонитриды в стали, что повышает "
        "жаропрочность сплава при высоких температурах эксплуатации. "
        "Термическая обработка существенно влияет на итоговую структуру."
    ).encode("utf-8")

    r = client.post(
        "/sources/upload",
        files={"file": ("doc.txt", content, "text/plain")},
        data={"title": "Тестовый документ", "source_type": "article", "authors": "", "date": ""},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["language"] == "ru"  # автоопределение (поле language не задано)
    assert len(client._vector_store.added_chunks) >= 1

    r = client.get("/sources")
    assert r.status_code == 200
    assert any(s["title"] == "Тестовый документ" for s in r.json())
