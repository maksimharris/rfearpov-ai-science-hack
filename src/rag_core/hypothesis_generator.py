"""
src/rag_core/hypothesis_generator.py

Оркестрация полного пайплайна генерации гипотез для одного вызова
POST /generate:

    TargetProblem
      -> multi-query retrieval (Chroma, реальная embedding-модель)
      -> извлечение сущностей (LLMClient.extract_entities — мок или реальный)
      -> генерация гипотез (LLMClient.generate_hypotheses — мок или реальный)
      -> ранжирование (ranking/ranker.py)
      -> оценка неопределённости (ranking/uncertainty.py)
      -> сохранение в storage (SQLite)
      -> логирование метрик (metrics/metrics_log.py, раздел 5 ТЗ)

Это единственное место, где эти модули соединяются вместе — api/routes
не должен дублировать эту логику.
"""

from __future__ import annotations

from uuid import UUID, uuid4

from models.schemas import (
    Chunk,
    GenerationRequest,
    GenerationResponse,
    Hypothesis,
    MetricsLogEntry,
)
from src.config import settings
from src.llm.client import LLMClient
from src.metrics import metrics_log
from src.ranking.ranker import rank_hypotheses
from src.ranking.uncertainty import annotate_uncertainty
from src.retrieval.multi_query import build_query_variants
from src.retrieval.vector_store import VectorStore
from src.storage.db import Storage

# Порог неопределённости, начиная с которого гипотезу считаем "отправленной
# на верификацию" эксперту (см. пороги в ranking/uncertainty.py:
# build_verification_recommendation). Эвристика, задокументирована в
# docs/decisions.md — в ТЗ конкретное правило отбора не задано.
VERIFICATION_UNCERTAINTY_THRESHOLD = 0.4

# Минимальная длина текста гипотезы/механизма, чтобы считать её прошедшей
# простую "смысловую проверку" (эвристика-заглушка вместо реальной
# семантической валидации LLM — раздел 5 ТЗ требует само поле в логе,
# но не описывает алгоритм проверки).
_SANITY_MIN_LEN = 20


def _passes_sanity_check(h: Hypothesis) -> bool:
    return (
        len(h.text.strip()) >= _SANITY_MIN_LEN
        and len(h.mechanism.strip()) >= _SANITY_MIN_LEN
        and len(h.assumptions) > 0
    )


def generate(
    request: GenerationRequest,
    llm_client: LLMClient,
    storage: Storage,
    vector_store: VectorStore,
) -> GenerationResponse:
    problem = request.problem
    storage.save_problem(problem)

    request_id = uuid4()
    warnings: list[str] = []

    # --- retrieval (multi-query, реальный embedding + Chroma) ---
    query_variants = build_query_variants(problem, settings.multi_query_count)
    retrieved = vector_store.query_multi(query_variants, top_k_per_query=settings.retrieval_top_k)

    if not retrieved:
        warnings.append(
            "Недостаточно релевантных источников по запросу: база знаний пуста "
            "или ни один чанк не найден. Гипотезы будут сформированы на основе "
            "общих механизмов без прямых ссылок на источники — загрузите "
            "документы через /sources/upload и повторите генерацию."
        )

    chunks: list[Chunk] = [
        Chunk(id=rc.chunk_id, source_id=rc.source_id, text=rc.text, chunk_index=rc.chunk_index)
        for rc in retrieved
    ]
    sources_by_id = storage.get_sources_by_ids(list({c.source_id for c in chunks}))

    # --- извлечение сущностей (мок или реальный LLM) ---
    entities = llm_client.extract_entities(chunks, sources_by_id)
    storage.save_entities(entities)

    # --- генерация гипотез (мок или реальный LLM) ---
    hypotheses, call_stats = llm_client.generate_hypotheses(
        problem, chunks, sources_by_id, request.top_k_hypotheses
    )
    for h in hypotheses:
        h.request_id = request_id

    # --- ранжирование и неопределённость ---
    hypotheses = rank_hypotheses(hypotheses, request.weights)
    hypotheses = annotate_uncertainty(hypotheses, sources_by_id)

    storage.save_hypotheses(hypotheses)

    # --- метрики (раздел 5 ТЗ) ---
    with_justification = sum(1 for h in hypotheses if h.cited_source_ids)
    passed_sanity = sum(1 for h in hypotheses if _passes_sanity_check(h))
    sent_for_verification = sum(
        1 for h in hypotheses if (h.uncertainty or 0.0) >= VERIFICATION_UNCERTAINTY_THRESHOLD
    )

    log_entry = MetricsLogEntry(
        request_id=request_id,
        problem_id=problem.id,
        model=call_stats.model,
        input_tokens=call_stats.input_tokens,
        output_tokens=call_stats.output_tokens,
        cached_tokens=call_stats.cached_tokens,
        tool_tokens=call_stats.tool_tokens,
        cost_usd=call_stats.cost_usd,
        attempts_to_valid_json=call_stats.attempts_to_valid_json,
        success_on_first_attempt=call_stats.success_on_first_attempt,
        hypotheses_generated=len(hypotheses),
        hypotheses_with_justification=with_justification,
        hypotheses_passed_sanity_check=passed_sanity,
        hypotheses_sent_for_verification=sent_for_verification,
        confirmed_count=0,
        rejected_count=0,
        generation_time_sec=call_stats.generation_time_sec,
        expert_comment=None,
        is_mock=call_stats.is_mock,
    )
    metrics_log.append_entry(log_entry)

    return GenerationResponse(
        problem_id=problem.id,
        request_id=request_id,
        hypotheses=hypotheses,
        warnings=warnings,
    )
