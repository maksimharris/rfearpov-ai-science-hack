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
from typing import Literal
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
# Карта проверки гипотезы (ТЗ v2, раздел 3e, требование 5)
# ---------------------------------------------------------------------------

class VerificationStep(BaseModel):
    """Один шаг карты проверки гипотезы — конкретный эксперимент/измерение,
    а не общий совет одной фразой."""

    step_number: int = Field(ge=1, description="Порядковый номер шага")
    description: str = Field(description="Что именно нужно сделать (эксперимент/измерение)")
    required_resources: list[str] = Field(
        default_factory=list,
        description="Необходимые оборудование, реагенты, время",
    )
    success_criteria: str = Field(description="Как понять, что гипотеза подтвердилась")
    failure_criteria: str = Field(description="Как понять, что гипотеза опровергнута")


# ---------------------------------------------------------------------------
# Противоречия и пробелы между источниками (ТЗ v2, раздел 3d, этап 4)
# ---------------------------------------------------------------------------

class ContradictionOrGap(BaseModel):
    """Одна запись о противоречии между источниками или пробеле в знаниях,
    найденном при анализе <sources> — формируется ДО списка гипотез
    (см. Приложение A, этап 4 мыслительного процесса эксперта)."""

    type: Literal["contradiction", "gap"] = Field(
        description="'contradiction' — источники противоречат друг другу; "
        "'gap' — комбинация параметров слабо покрыта источниками"
    )
    description: str = Field(description="Описание противоречия/пробела")
    source_ids_involved: list[UUID] = Field(
        default_factory=list,
        description="Источники, между которыми обнаружено противоречие (пусто для gap, если неприменимо)",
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

    hypothesis_type: Literal["evidence_based", "speculative"] = Field(
        default="evidence_based",
        description=(
            "ТЗ v2, раздел 3f: 'speculative' — гипотеза сформирована без опоры на "
            "источники (пользователь явно согласился при нехватке релевантной "
            "литературы, allow_speculative=True); ОБЯЗАНА визуально отделяться от "
            "evidence_based в UI и не должна иметь cited_source_ids."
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
        description=(
            "Источники, использованные при генерации и обосновании. Обязательно "
            "непусто для hypothesis_type='evidence_based' (ТЗ v2, требование 8); "
            "всегда пусто для 'speculative'."
        ),
    )
    entity_ids: list[UUID] = Field(
        default_factory=list,
        description="Сущности (из Entity-хранилища), связанные с гипотезой — резолвятся из mentioned_entity_names",
    )
    mentioned_entity_names: list[str] = Field(
        default_factory=list,
        description=(
            "ТЗ v2, Приложение A: LLM/мок возвращают 'entity_ids_mentioned' как "
            "свободные названия сущностей (например 'рутений', 'гамма-штрих фаза'), "
            "а не UUID нашего Entity-хранилища — сырые названия хранятся здесь, "
            "entity_ids заполняется best-effort резолвом имён в rag_core. См. "
            "docs/decisions.md."
        ),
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
        description=(
            "Однострочная рекомендация от ranking/uncertainty.py на основе "
            "согласованности источников. С ТЗ v2 основным UI-полем стала "
            "verification_plan (пошаговая карта) — это поле сохранено для "
            "обратной совместимости и как краткая сводка."
        ),
    )
    verification_plan: list[VerificationStep] = Field(
        default_factory=list,
        description=(
            "ТЗ v2, раздел 3e, требование 5: пошаговая карта проверки гипотезы "
            "(2-4 шага), формируется LLM/моком в том же вызове, что и сама "
            "гипотеза — НЕ генерируется отдельным запросом."
        ),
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
    """Веса критериев ранжирования, задаваемые пользователем.

    ТЗ v2, раздел 3a, требования 3 и 7: значения по умолчанию изменены — вес
    score_business_impact доминирует (0.40) осознанно, это не "одно из
    равных" значений, а приоритет заказчика."""

    novelty: float = Field(default=0.20, ge=0.0, le=1.0)
    business_impact: float = Field(default=0.40, ge=0.0, le=1.0)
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
    allow_speculative: bool = Field(
        default=False,
        description=(
            "ТЗ v2, раздел 3f, требование 6: пользователь явно согласился получить "
            "гипотетическую версию при нехватке релевантных источников. Устанавливается "
            "только повторным вызовом /generate после того, как первый вызов вернул "
            "sufficient_sources=false — не выставляется автоматически."
        ),
    )


class RerankRequest(BaseModel):
    """Тело запроса POST /rerank.

    ТЗ v2, раздел 3a, требование 7: пользователь может менять веса критериев
    ранжирования в UI и мгновенно видеть пересчитанный порядок гипотез БЕЗ
    повторного вызова LLM — /generate вызывается один раз, а дальнейшие
    изменения весов идут через этот лёгкий эндпоинт, который лишь применяет
    ranking/ranker.py к уже сгенерированным гипотезам (передаются клиентом
    целиком, т.к. Streamlit хранит последний GenerationResponse в
    st.session_state и не обязан заново читать их из storage)."""

    hypotheses: list[Hypothesis]
    weights: RankingWeights = Field(default_factory=RankingWeights)


class GenerationResponse(BaseModel):
    """Ответ POST /generate.

    ТЗ v2, раздел 3d (требование 2): структура ответа явно проходит все 5
    этапов мыслительного процесса эксперта — domain_description,
    assumptions_and_context и contradictions_and_gaps формируются ДО списка
    hypotheses и должны отображаться в UI, а не быть скрытой внутренней
    структурой."""

    problem_id: UUID
    request_id: UUID

    domain_description: str = Field(
        default="",
        description="Этап 2: краткое резюме того, что известно по теме из найденных источников",
    )
    assumptions_and_context: list[str] = Field(
        default_factory=list,
        description="Этап 3: общие допущения о предметной области (не о конкретной гипотезе)",
    )
    contradictions_and_gaps: list[ContradictionOrGap] = Field(
        default_factory=list,
        description="Этап 4: противоречия между источниками и пробелы в знаниях",
    )

    sufficient_sources: bool = Field(
        default=True,
        description=(
            "ТЗ v2, раздел 3f: False — retrieval нашёл меньше MIN_RELEVANCE_SCORE-"
            "релевантных чанков, чем требуется. В этом случае hypotheses пусто (если "
            "запрос не был сделан с allow_speculative=True), а warnings объясняет нехватку."
        ),
    )

    hypotheses: list[Hypothesis]
    warnings: list[str] = Field(
        default_factory=list,
        description="Например: 'Недостаточно релевантных источников по запросу'",
    )


# ---------------------------------------------------------------------------
# Лог метрик генерации (раздел 5 ТЗ, требование 9)
#
# С версии v2 ТЗ файл metrics_hypothesis_factory.xlsx стал доступен в
# каталоге проекта — поля и порядок ниже сверены с реальным листом
# «Лог запросов» (заголовки колонок A-S) один в один: Дата, ID запроса,
# Модель (Lite/Pro), Входные/Выходные/Кэшированные токены, Токены
# инструментов, Стоимость запроса (руб — НЕ USD, как ошибочно предполагалось
# в v1 до появления файла), Попыток до валидного JSON, Успех с 1-й попытки,
# Гипотез сгенерировано/с обоснованием/прошедших проверку/отправлено на
# верификацию/confirmed/rejected, Время генерации, Время анализа экспертом
# вручную (новое — заполняется пользователем вручную, система не может его
# знать), Комментарий эксперта. Поля is_speculative/sufficient_sources —
# расширение сверх оригинального файла (ТЗ v2, раздел 3f/5) — см.
# docs/decisions.md.
# ---------------------------------------------------------------------------

class MetricsLogEntry(BaseModel):
    """Одна строка лога запросов генерации — эквивалент строки листа
    «Лог запросов» из metrics_hypothesis_factory.xlsx."""

    request_id: UUID = Field(default_factory=uuid4, description="ID запроса генерации")
    problem_id: UUID = Field(description="Ссылка на TargetProblem")
    date: datetime = Field(default_factory=datetime.utcnow, description="Дата и время запроса")
    model: str = Field(
        description=(
            "Категория модели по листу «Лог запросов»: 'Mock' (расширение "
            "сверх оригинального файла, где допустимы только Lite/Pro), "
            "'Lite' или 'Pro' — см. docs/decisions.md о выборе категории "
            "для Qwen3-235B-A22B-FP8, которого нет в исходном тарифном листе."
        )
    )

    input_tokens: int = Field(default=0, ge=0, description="Входные токены")
    output_tokens: int = Field(default=0, ge=0, description="Выходные токены")
    cached_tokens: int = Field(default=0, ge=0, description="Кэшированные токены")
    tool_tokens: int = Field(default=0, ge=0, description="Токены инструментов")
    cost_rub: float = Field(default=0.0, ge=0.0, description="Стоимость запроса, руб")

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
    expert_manual_analysis_hours: float | None = Field(
        default=None,
        description=(
            "Время, которое эксперт потратил бы на такой же анализ вручную, ч. "
            "Система не может это измерить сама — поле заполняется пользователем "
            "вручную в экспортированном файле (используется на листе «Дашборд» "
            "для метрики сокращения времени анализа)."
        ),
    )
    expert_comment: str | None = Field(
        default=None, description="Комментарий эксперта (последний по времени на момент экспорта)"
    )

    is_speculative: bool = Field(
        default=False,
        description=(
            "ТЗ v2, раздел 3f/5: True, если хотя бы одна гипотеза в этом запросе "
            "имеет hypothesis_type='speculative'. Расширение сверх оригинального "
            "metrics_hypothesis_factory.xlsx — см. docs/decisions.md."
        ),
    )
    sufficient_sources: bool = Field(
        default=True,
        description="Значение GenerationResponse.sufficient_sources для этого запроса (расширение)",
    )

    is_mock: bool = Field(
        default=True,
        description=(
            "true — вызов сделан MockLLMClient, токены/стоимость условны (оценка по "
            "длине текста), после подключения реального LLM данные нужно "
            "пересчитать заново; false — реальный вызов LLM"
        ),
    )
