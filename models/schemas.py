"""
models/schemas.py

Единая модель данных проекта «Фабрика гипотез».

Все модули системы (ingestion, retrieval, rag_core, ranking, feedback,
export, api, frontend) импортируют модели из этого файла и не создают
собственных локальных копий полей. Любое изменение структуры данных
вносится только здесь.

Требования: pydantic>=2.0
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Перечисления (Enums)
# ---------------------------------------------------------------------------

class Direction(str, Enum):
    """Направление желаемого изменения целевого свойства."""
    increase = "increase"
    decrease = "decrease"
    stabilize = "stabilize"


class SourceType(str, Enum):
    """Тип источника знаний."""
    article = "article"
    patent = "patent"
    report = "report"
    experiment_data = "experiment_data"


class EntityType(str, Enum):
    """Тип извлечённой сущности."""
    material = "material"
    parameter = "parameter"
    process = "process"
    property = "property"


class FeedbackStatus(str, Enum):
    """Статус экспертной верификации гипотезы."""
    pending = "pending"
    confirmed = "confirmed"
    rejected = "rejected"


class RelationType(str, Enum):
    """Тип связи между сущностями в графе знаний."""
    influences = "influences"
    correlates_with = "correlates_with"
    contradicts = "contradicts"
    part_of = "part_of"


# ---------------------------------------------------------------------------
# Ограничения и входная проблема
# ---------------------------------------------------------------------------

class Constraints(BaseModel):
    """Структурированные ограничения, заданные пользователем."""

    available_materials: list[str] = Field(
        default_factory=list,
        description="Доступное сырьё/материалы",
    )
    budget: str | None = Field(
        default=None,
        description="Бюджетное ограничение в свободной форме",
    )
    equipment: list[str] = Field(
        default_factory=list,
        description="Доступное оборудование",
    )
    regulatory: list[str] = Field(
        default_factory=list,
        description="Нормативные требования",
    )
    excluded_directions: list[str] = Field(
        default_factory=list,
        description="Направления, исключаемые из рассмотрения",
    )


class TargetProblem(BaseModel):
    """Целевая проблема/свойство, введённые пользователем на шаге 1."""

    id: UUID = Field(default_factory=uuid4)
    raw_text: str = Field(
        description="Исходная формулировка проблемы в свободном тексте",
    )
    target_property: str = Field(
        description="Целевое свойство или параметр, например «жаропрочность»",
    )
    target_object: str = Field(
        description="Объект оптимизации: материал, состав, процесс",
    )
    direction: Direction = Field(
        description="Направление желаемого изменения",
    )
    target_value: str | None = Field(
        default=None,
        description="Целевая величина изменения, например «+15%»",
    )
    constraint_text: str | None = Field(
        default=None,
        description="Свободный текст дополнительных ограничений",
    )
    constraints: Constraints = Field(default_factory=Constraints)
    domain: str | None = Field(
        default=None,
        description="Предметная область: металлургия, полимеры и т.п.",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Источники знаний и чанки
# ---------------------------------------------------------------------------

class Source(BaseModel):
    """Источник знаний: статья, патент, отчёт или набор экспериментальных данных."""

    id: UUID = Field(default_factory=uuid4)
    title: str = Field(description="Название документа")
    authors: list[str] = Field(default_factory=list)
    date: date_type | None = Field(default=None, description="Дата публикации/эксперимента")
    source_type: SourceType
    language: str = Field(description="Язык оригинала документа, например 'ru', 'en', 'zh'")
    file_path: str | None = Field(
        default=None,
        description="Путь к исходному файлу в data/raw/",
    )
    trust_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Вес доверия источнику; растёт при подтверждении гипотез на его основе (п.14)",
    )

    @field_validator("trust_weight")
    @classmethod
    def clamp_trust_weight(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class Chunk(BaseModel):
    """Фрагмент текста источника, на который считается эмбеддинг."""

    id: UUID = Field(default_factory=uuid4)
    source_id: UUID = Field(description="Ссылка на Source")
    text: str = Field(description="Текст чанка")
    chunk_index: int = Field(description="Порядковый номер чанка внутри источника")
    embedding: list[float] | None = Field(
        default=None,
        description="Векторное представление чанка; None до вычисления эмбеддинга",
    )


# ---------------------------------------------------------------------------
# Извлечённые сущности и связи
# ---------------------------------------------------------------------------

class Entity(BaseModel):
    """Сущность, извлечённая из источников: материал, параметр, процесс, свойство."""

    id: UUID = Field(default_factory=uuid4)
    name: str = Field(description="Название сущности")
    type: EntityType
    source_ids: list[UUID] = Field(
        default_factory=list,
        description="Источники, из которых извлечена сущность",
    )


class Relation(BaseModel):
    """Связь между двумя сущностями в графе знаний (для визуализации, п.8)."""

    id: UUID = Field(default_factory=uuid4)
    source_entity_id: UUID
    target_entity_id: UUID
    relation_type: RelationType
    description: str | None = Field(
        default=None,
        description="Краткое описание характера связи",
    )
    source_ids: list[UUID] = Field(
        default_factory=list,
        description="Источники, подтверждающие эту связь",
    )


# ---------------------------------------------------------------------------
# Гипотеза
# ---------------------------------------------------------------------------

class Hypothesis(BaseModel):
    """
    Сгенерированная гипотеза — центральная сущность системы.

    Заполняется одним structured-output вызовом LLM (text, mechanism,
    assumptions, justification, cited_source_ids, entity_ids и
    предварительные оценки критериев), затем дополняется модулями
    ranking (final_rank_score), uncertainty (uncertainty,
    verification_recommendation) и feedback (feedback_status).
    """

    id: UUID = Field(default_factory=uuid4)
    problem_id: UUID = Field(description="Ссылка на TargetProblem, для которой сгенерирована гипотеза")
    request_id: UUID | None = Field(
        default=None,
        description=(
            "Ссылка на конкретный вызов генерации (см. MetricsLogEntry.request_id). "
            "Поле добавлено сверх исходного контракта 08.07: нужно, чтобы связать "
            "гипотезу со строкой лога метрик, т.к. для одной TargetProblem можно "
            "запускать генерацию несколько раз. См. docs/decisions.md."
        ),
    )

    text: str = Field(description="Формулировка гипотезы")
    mechanism: str = Field(description="Предполагаемый механизм воздействия")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Допущения, на которых строится гипотеза",
    )

    justification: str = Field(
        description="Текстовое обоснование гипотезы со ссылками на источники",
    )
    cited_source_ids: list[UUID] = Field(
        default_factory=list,
        description="Источники, использованные при генерации и обосновании",
    )
    entity_ids: list[UUID] = Field(
        default_factory=list,
        description="Сущности, связанные с гипотезой",
    )

    # Предварительные оценки критериев — заполняются LLM при генерации,
    # шкала 0-10 в обоих направлениях (для risk выше значит рискованнее).
    score_novelty: float = Field(ge=0, le=10, description="Оценка новизны")
    score_business_impact: float = Field(ge=0, le=10, description="Оценка бизнес-эффекта")
    score_feasibility: float = Field(ge=0, le=10, description="Оценка реализуемости")
    score_risk: float = Field(ge=0, le=10, description="Оценка риска")

    # Заполняется модулем ranking/ranker.py
    final_rank_score: float | None = Field(
        default=None,
        description="Итоговый взвешенный скор с учётом пользовательских весов критериев",
    )

    # Заполняется модулем ranking/uncertainty.py
    uncertainty: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Оценка неопределённости на основе согласованности источников (0 — уверенно, 1 — очень неопределённо)",
    )
    verification_recommendation: str | None = Field(
        default=None,
        description="Рекомендация по эксперименту для проверки гипотезы",
    )

    # Заполняется модулем feedback/feedback_store.py
    feedback_status: FeedbackStatus = Field(default=FeedbackStatus.pending)
    expert_comment: str | None = Field(
        default=None,
        description="Комментарий эксперта при подтверждении/отклонении гипотезы",
    )

    created_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("score_risk", "score_novelty", "score_business_impact", "score_feasibility")
    @classmethod
    def clamp_score(cls, v: float) -> float:
        return max(0.0, min(10.0, v))


# ---------------------------------------------------------------------------
# Настройки ранжирования (передаются из интерфейса в ranker, п.7)
# ---------------------------------------------------------------------------

class RankingWeights(BaseModel):
    """Веса критериев ранжирования, задаваемые пользователем."""

    novelty: float = Field(default=0.25, ge=0.0, le=1.0)
    business_impact: float = Field(default=0.35, ge=0.0, le=1.0)
    feasibility: float = Field(default=0.25, ge=0.0, le=1.0)
    risk: float = Field(default=0.15, ge=0.0, le=1.0)

    @field_validator("risk")
    @classmethod
    def weights_are_reasonable(cls, v: float, info) -> float:
        # Мягкая проверка: предупреждение через исключение не бросаем,
        # чтобы не мешать пользователю экспериментировать с весами,
        # но сумма весов обычно должна быть близка к 1.0.
        return v


# ---------------------------------------------------------------------------
# Обратная связь эксперта (используется feedback_store.py)
# ---------------------------------------------------------------------------

class FeedbackEntry(BaseModel):
    """Запись об оценке гипотезы экспертом."""

    id: UUID = Field(default_factory=uuid4)
    hypothesis_id: UUID
    status: FeedbackStatus
    comment: str | None = None
    expert_name: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Ответ API-эндпоинта генерации (используется src/api/routes)
# ---------------------------------------------------------------------------

class GenerationRequest(BaseModel):
    """Тело запроса POST /generate."""

    problem: TargetProblem
    weights: RankingWeights = Field(default_factory=RankingWeights)
    top_k_hypotheses: int = Field(default=10, ge=1, le=50)


class GenerationResponse(BaseModel):
    """Ответ POST /generate."""

    problem_id: UUID
    request_id: UUID
    hypotheses: list[Hypothesis]
    warnings: list[str] = Field(
        default_factory=list,
        description="Например: 'Недостаточно релевантных источников по запросу'",
    )


# ---------------------------------------------------------------------------
# Лог метрик генерации (раздел 5 ТЗ для Claude Code)
#
# Добавлено сверх исходного контракта, т.к. на момент разработки в каталоге
# проекта отсутствовал файл metrics_hypothesis_factory.xlsx, определяющий
# точные названия столбцов листа «Лог запросов». Поля ниже названы по
# перечислению из текста ТЗ (раздел 5) один в один; порядок и русские
# заголовки для экспорта заданы в scripts/export_metrics.py и должны быть
# сверены/переименованы, когда файл metrics_hypothesis_factory.xlsx станет
# доступен (см. docs/decisions.md).
# ---------------------------------------------------------------------------

class MetricsLogEntry(BaseModel):
    """Одна строка лога запросов генерации — эквивалент строки листа
    «Лог запросов» из metrics_hypothesis_factory.xlsx."""

    request_id: UUID = Field(default_factory=uuid4, description="ID запроса генерации")
    problem_id: UUID = Field(description="Ссылка на TargetProblem")
    date: datetime = Field(default_factory=datetime.utcnow, description="Дата и время запроса")
    model: str = Field(description="Имя модели (для мока — имя мок-профиля)")

    input_tokens: int = Field(default=0, ge=0, description="Входные токены")
    output_tokens: int = Field(default=0, ge=0, description="Выходные токены")
    cached_tokens: int = Field(default=0, ge=0, description="Кэшированные токены")
    tool_tokens: int = Field(default=0, ge=0, description="Инструментальные токены")
    cost_usd: float = Field(default=0.0, ge=0.0, description="Стоимость запроса, USD")

    attempts_to_valid_json: int = Field(
        default=1, ge=1, description="Число попыток до получения валидного JSON"
    )
    success_on_first_attempt: bool = Field(
        default=True, description="Факт успеха с первой попытки"
    )

    hypotheses_generated: int = Field(default=0, ge=0, description="Число сгенерированных гипотез")
    hypotheses_with_justification: int = Field(
        default=0, ge=0, description="Число гипотез с обоснованием"
    )
    hypotheses_passed_sanity_check: int = Field(
        default=0, ge=0, description="Число гипотез, прошедших смысловую проверку"
    )
    hypotheses_sent_for_verification: int = Field(
        default=0, ge=0, description="Число гипотез, отправленных на верификацию эксперту"
    )

    confirmed_count: int = Field(default=0, ge=0, description="Число гипотез со статусом confirmed")
    rejected_count: int = Field(default=0, ge=0, description="Число гипотез со статусом rejected")

    generation_time_sec: float = Field(default=0.0, ge=0.0, description="Время генерации, сек")
    expert_comment: str | None = Field(
        default=None, description="Комментарий эксперта (последний по времени на момент экспорта)"
    )

    is_mock: bool = Field(
        default=True,
        description=(
            "true — вызов сделан MockLLMClient, токены/стоимость условны (оценка по "
            "длине текста), после подключения реального LLM данные нужно "
            "пересчитать заново; false — реальный вызов LLM"
        ),
    )
