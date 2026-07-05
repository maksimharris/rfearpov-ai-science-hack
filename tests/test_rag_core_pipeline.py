"""
Интеграционный тест полного пайплайна rag_core.hypothesis_generator.generate()
на MockLLMClient + реальном Storage (SQLite, tmp) + фейковом VectorStore
(без реальной embedding-модели/Chroma — тестируется именно оркестрация:
ветки sufficient/insufficient/speculative, ranking, uncertainty, метрики).
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from models.schemas import Direction, GenerationRequest, Source, SourceType, TargetProblem
from src.llm.client import MockLLMClient
from src.rag_core.hypothesis_generator import generate
from src.retrieval.vector_store import RetrievedChunk
from src.storage.db import Storage


class FakeVectorStore:
    """Подменяет реальный VectorStore: возвращает заранее заданные
    RetrievedChunk без обращения к Chroma/embedding-модели."""

    def __init__(self, chunks_to_return: list[RetrievedChunk]):
        self._chunks = chunks_to_return

    def query_multi(self, query_texts, top_k_per_query, trust_weights=None):
        return self._chunks


@pytest.fixture()
def storage(tmp_path) -> Storage:
    return Storage(db_path=str(tmp_path / "test.db"))


def make_problem() -> TargetProblem:
    return TargetProblem(
        raw_text="Нужно повысить жаропрочность никелевого сплава на 15%",
        target_property="жаропрочность",
        target_object="никелевый сплав",
        direction=Direction.increase,
    )


def test_sufficient_sources_produces_ranked_hypotheses(storage):
    source = Source(title="Источник A", source_type=SourceType.article, language="ru", trust_weight=0.9)
    storage.save_source(source)

    chunks = [
        RetrievedChunk(chunk_id=uuid4(), source_id=source.id, chunk_index=0, text="Рутений повышает жаропрочность", distance=0.1, relevance_score=0.9),
        RetrievedChunk(chunk_id=uuid4(), source_id=source.id, chunk_index=1, text="Легирование бором упрочняет границы зерен", distance=0.15, relevance_score=0.85),
    ]
    vector_store = FakeVectorStore(chunks)
    llm_client = MockLLMClient()

    request = GenerationRequest(problem=make_problem(), top_k_hypotheses=4)
    response = generate(request, llm_client, storage, vector_store)

    assert response.sufficient_sources is True
    assert len(response.hypotheses) >= 3
    scores = [h.final_rank_score for h in response.hypotheses]
    assert scores == sorted(scores, reverse=True)
    for h in response.hypotheses:
        assert h.uncertainty is not None
        assert h.cited_source_ids

    # гипотезы реально сохранены в storage и доступны по problem_id
    stored = storage.get_hypotheses_by_problem(request.problem.id)
    assert len(stored) == len(response.hypotheses)

    # строка метрик записана
    rows = __import__("src.metrics.metrics_log", fromlist=["read_all_rows"]).read_all_rows(
        __import__("src.config", fromlist=["settings"]).settings.metrics_log_path
    )
    assert len(rows) >= 1


def test_insufficient_sources_without_speculative_short_circuits(storage):
    vector_store = FakeVectorStore([])  # ничего не найдено
    llm_client = MockLLMClient()

    request = GenerationRequest(problem=make_problem(), top_k_hypotheses=4, allow_speculative=False)
    response = generate(request, llm_client, storage, vector_store)

    assert response.sufficient_sources is False
    assert response.hypotheses == []
    assert response.warnings


def test_insufficient_sources_with_speculative_generates_hypotheses(storage):
    vector_store = FakeVectorStore([])
    llm_client = MockLLMClient()

    request = GenerationRequest(problem=make_problem(), top_k_hypotheses=3, allow_speculative=True)
    response = generate(request, llm_client, storage, vector_store)

    assert response.sufficient_sources is False
    assert len(response.hypotheses) >= 3
    for h in response.hypotheses:
        assert h.hypothesis_type == "speculative"
        assert h.cited_source_ids == []
