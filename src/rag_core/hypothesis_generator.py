"""
src/rag_core/hypothesis_generator.py

Оркестрация полного пайплайна генерации гипотез для одного вызова
POST /generate (ТЗ v2):

    TargetProblem
      -> multi-query retrieval (Chroma, реальная embedding-модель,
         скор релевантности взвешен по trust_weight источников)
      -> проверка достаточности источников (раздел 3f) ДО вызова LLM
      -> генерация (LLMClient.generate_hypotheses — мок или реальный
         YandexLLMClient), 5-этапная структура ответа (раздел 3d)
      -> резолв упомянутых сущностей в Entity-хранилище
      -> ранжирование (ranking/ranker.py) и оценка неопределённости
      -> сохранение в storage (SQLite)
      -> логирование метрик (metrics/metrics_log.py, раздел 5)
"""

from __future__ import annotations

from uuid import UUID, uuid4

from models.schemas import (
    Chunk,
    Entity,
    EntityType,
    GenerationRequest,
    GenerationResponse,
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

VERIFICATION_UNCERTAINTY_THRESHOLD = 0.4
_SANITY_MIN_LEN = 20


def _passes_sanity_check(h) -> bool:
    return (
        len(h.text.strip()) >= _SANITY_MIN_LEN
        and len(h.mechanism.strip()) >= _SANITY_MIN_LEN
        and len(h.assumptions) > 0
    )


def _model_category(is_mock: bool, model_name: str) -> str:
    """Категория модели для листа «Лог запросов» metrics_hypothesis_factory.xlsx
    (допустимые значения там — Lite/Pro; 'Mock' — расширение сверх
    оригинального файла для строк, где реальный LLM не вызывался).

    Qwen3-235B-A22B-FP8 не относится ни к Lite, ни к Pro в буквальном
    смысле (это отдельная линейка YandexGPT, а не Qwen) — категория 'Pro'
    выбрана как приближение (большая модель, дороже Lite), см.
    docs/decisions.md. Точный тариф нужно уточнить пользователю в консоли
    Yandex Cloud и, при необходимости, поправить здесь.
    """
    if is_mock:
        return "Mock"
    return "Pro"


def _resolve_entities(hypotheses: list, storage: Storage) -> None:
    """Best-effort резолв mentioned_entity_names в Entity-хранилище: ищет
    существующую сущность с таким же именем (без учёта регистра), иначе
    создаёт новую с эвристически угаданным типом. Мутирует
    hypothesis.entity_ids на месте."""
    existing = {e.name.lower(): e for e in storage.list_entities()}
    new_entities: list[Entity] = []

    property_hints = ("прочность", "стойкость", "твёрдость", "твердость", "пластичн", "resistance", "strength", "性")
    process_hints = ("обработ", "закалк", "отпуск", "легирован", "синтез", "treatment", "process", "工艺", "处理")

    for h in hypotheses:
        ids: list[UUID] = []
        for name in h.mentioned_entity_names:
            key = name.lower()
            entity = existing.get(key)
            if entity is None:
                lowered = key
                if any(hint in lowered for hint in property_hints):
                    etype = EntityType.property
                elif any(hint in lowered for hint in process_hints):
                    etype = EntityType.process
                else:
                    etype = EntityType.material
                entity = Entity(name=name, type=etype, source_ids=list(h.cited_source_ids))
                existing[key] = entity
                new_entities.append(entity)
            ids.append(entity.id)
        h.entity_ids = list(dict.fromkeys(ids))

    if new_entities:
        storage.save_entities(new_entities)


def generate(
    request: GenerationRequest,
    llm_client: LLMClient,
    storage: Storage,
    vector_store: VectorStore,
) -> GenerationResponse:
    problem = request.problem
    storage.save_problem(problem)

    canonical_request_id = uuid4()

    # --- trust-взвешенный multi-query retrieval (раздел 3c, требование 4) ---
    trust_weights = {s.id: s.trust_weight for s in storage.list_sources()}
    query_variants = build_query_variants(problem, settings.multi_query_count)
    retrieved = vector_store.query_multi(
        query_variants, top_k_per_query=settings.retrieval_top_k, trust_weights=trust_weights
    )

    # --- проверка достаточности источников ДО вызова LLM (раздел 3f) ---
    passing = [rc for rc in retrieved if rc.relevance_score >= settings.min_relevance_score]
    sufficient = len(passing) >= settings.min_relevant_chunks

    if not sufficient and not request.allow_speculative:
        response = GenerationResponse(
            problem_id=problem.id,
            request_id=canonical_request_id,
            domain_description="",
            assumptions_and_context=[],
            contradictions_and_gaps=[],
            sufficient_sources=False,
            hypotheses=[],
            warnings=[
                "Недостаточно релевантных источников по запросу "
                f"(найдено релевантных чанков: {len(passing)}, нужно минимум "
                f"{settings.min_relevant_chunks}). Загрузите документы по теме "
                "через /sources/upload или повторите запрос с "
                "allow_speculative=true, чтобы получить гипотетическую версию."
            ],
        )
        log_entry = MetricsLogEntry(
            request_id=canonical_request_id,
            problem_id=problem.id,
            model=_model_category(settings.llm_provider == "mock", settings.llm_model_name),
            hypotheses_generated=0,
            sufficient_sources=False,
            is_speculative=False,
            is_mock=(settings.llm_provider == "mock"),
        )
        metrics_log.append_entry(log_entry)
        return response

    if sufficient:
        chunks: list[Chunk] = [
            Chunk(id=rc.chunk_id, source_id=rc.source_id, text=rc.text, chunk_index=rc.chunk_index)
            for rc in passing
        ]
        sources_by_id = storage.get_sources_by_ids(list({c.source_id for c in chunks}))
    else:
        # allow_speculative=True, но источников объективно недостаточно —
        # намеренно вызываем LLM/мок с пустым списком чанков, чтобы
        # гарантированно получить speculative-ветку (раздел 3f), а не
        # смешивать несколько слабых чанков с "как бы evidence_based" ответом.
        chunks = []
        sources_by_id = {}

    response, call_stats = llm_client.generate_hypotheses(request, chunks, sources_by_id)
    response.problem_id = problem.id
    response.request_id = canonical_request_id
    for h in response.hypotheses:
        h.request_id = canonical_request_id

    _resolve_entities(response.hypotheses, storage)

    response.hypotheses = rank_hypotheses(response.hypotheses, request.weights)
    response.hypotheses = annotate_uncertainty(response.hypotheses, storage.get_sources_by_ids(
        list({sid for h in response.hypotheses for sid in h.cited_source_ids})
    ))

    storage.save_hypotheses(response.hypotheses)

    with_justification = sum(1 for h in response.hypotheses if h.cited_source_ids)
    passed_sanity = sum(1 for h in response.hypotheses if _passes_sanity_check(h))
    sent_for_verification = sum(
        1 for h in response.hypotheses if (h.uncertainty or 0.0) >= VERIFICATION_UNCERTAINTY_THRESHOLD
    )
    is_speculative = any(h.hypothesis_type == "speculative" for h in response.hypotheses)

    log_entry = MetricsLogEntry(
        request_id=canonical_request_id,
        problem_id=problem.id,
        model=_model_category(call_stats.is_mock, call_stats.model),
        input_tokens=call_stats.input_tokens,
        output_tokens=call_stats.output_tokens,
        cached_tokens=call_stats.cached_tokens,
        tool_tokens=call_stats.tool_tokens,
        cost_rub=call_stats.cost_rub,
        attempts_to_valid_json=call_stats.attempts_to_valid_json,
        success_on_first_attempt=call_stats.success_on_first_attempt,
        hypotheses_generated=len(response.hypotheses),
        hypotheses_with_justification=with_justification,
        hypotheses_passed_sanity_check=passed_sanity,
        hypotheses_sent_for_verification=sent_for_verification,
        confirmed_count=0,
        rejected_count=0,
        generation_time_sec=call_stats.generation_time_sec,
        expert_manual_analysis_hours=None,
        expert_comment=None,
        is_speculative=is_speculative,
        sufficient_sources=response.sufficient_sources,
        is_mock=call_stats.is_mock,
    )
    metrics_log.append_entry(log_entry)

    return response
