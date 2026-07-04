"""
src/llm/client.py

Слой абстракции над LLM-провайдером.

КРИТИЧЕСКОЕ ОГРАНИЧЕНИЕ (раздел 4 ТЗ для Claude Code): в этой кодовой базе
не должно быть ни одного реального сетевого вызова к какому-либо LLM API.
`MockLLMClient` работает полностью локально и детерминированно (без сети).
`YandexLLMClient` — заглушка с `NotImplementedError`, чтобы пользователь
мог подключить реальный провайдер самостоятельно, когда купит API-ключ
(см. README.md, раздел "Как подключить реальный LLM").

Выбор активного клиента управляется переменной окружения LLM_PROVIDER
(см. src/config.py): "mock" (по умолчанию) или "yandex"/"real".
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass
from uuid import UUID

from models.schemas import (
    Chunk,
    Direction,
    Entity,
    EntityType,
    Hypothesis,
    Source,
    TargetProblem,
)
from src.llm.mock_data import direction_verb, make_rng, pick_templates
from src.llm import mock_data as _md


@dataclass
class GenerationCallStats:
    """Метрики одного вызова generate_hypotheses — подмножество полей
    MetricsLogEntry, которые знает только сам LLM-клиент. Остальные поля
    (problem_id, request_id, confirmed/rejected и т.п.) добавляет вызывающий
    код (src/rag_core/hypothesis_generator.py) при записи в лог."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    tool_tokens: int = 0
    cost_usd: float = 0.0
    attempts_to_valid_json: int = 1
    success_on_first_attempt: bool = True
    generation_time_sec: float = 0.0
    is_mock: bool = True


class LLMClient(abc.ABC):
    """Абстрактный интерфейс LLM-клиента. Все реализации (мок и реальные)
    обязаны придерживаться этой сигнатуры, чтобы rag_core не знал, с каким
    именно провайдером работает."""

    @abc.abstractmethod
    def generate_hypotheses(
        self,
        problem: TargetProblem,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
        top_k: int,
    ) -> tuple[list[Hypothesis], GenerationCallStats]:
        """Сгенерировать до `top_k` гипотез на основе целевой проблемы и
        найденных чанков. Возвращает гипотезы БЕЗ проставленных
        final_rank_score/uncertainty (это заполняют ranking-модули) и
        метрики вызова для лога."""
        raise NotImplementedError

    @abc.abstractmethod
    def extract_entities(
        self,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> list[Entity]:
        """Извлечь сущности (материалы/параметры/процессы/свойства) из
        переданных чанков."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# MockLLMClient — полностью рабочая локальная реализация без сети
# ---------------------------------------------------------------------------

_TOKENS_PER_CHAR_RU = 1 / 3.2  # грубая оценка: ~3.2 символа на токен для русского текста
_MOCK_PRICE_PER_1K_INPUT_USD = 0.003   # условная величина для оценки "как если бы" — НЕ реальный тариф
_MOCK_PRICE_PER_1K_OUTPUT_USD = 0.015  # условная величина для оценки "как если бы" — НЕ реальный тариф


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) * _TOKENS_PER_CHAR_RU))


class MockLLMClient(LLMClient):
    """Локальная имитация LLM для генерации гипотез по материаловедению/
    металлургии. Не делает сетевых вызовов. Используется по умолчанию
    (LLM_PROVIDER=mock) для демо и для проверки всего пайплайна."""

    model_name = "mock-materials-hypothesis-v1"

    def generate_hypotheses(
        self,
        problem: TargetProblem,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
        top_k: int,
    ) -> tuple[list[Hypothesis], GenerationCallStats]:
        t0 = time.perf_counter()

        rng = make_rng(f"{problem.id}:{len(chunks)}")
        n_hyp = min(top_k, max(3, min(6, len(_md.MECHANISM_TEMPLATES))))
        templates = pick_templates(rng, n_hyp)

        input_text_for_estimate = problem.raw_text + " ".join(c.text for c in chunks)
        hypotheses: list[Hypothesis] = []
        output_text_total = ""

        # эмулируем 1-2 попытки получения валидного JSON, чтобы лог метрик
        # выглядел реалистично (иногда structured-output парсится не с первого раза)
        attempts = 1 if rng.random() > 0.15 else 2

        available_chunks = chunks if chunks else []

        for tpl in templates:
            additive = rng.choice(_md._ADDITIVES)
            surface_method = rng.choice(_md._SURFACE_METHODS)

            text = tpl.text_template.format(
                target_object=problem.target_object,
                target_property=problem.target_property,
                direction_verb=direction_verb(problem.direction),
                additive=additive,
                surface_method=surface_method,
            )

            # выбираем 1-2 чанка для обоснования (если они есть)
            cited_chunks = (
                rng.sample(available_chunks, k=min(2, len(available_chunks)))
                if available_chunks
                else []
            )
            cited_source_ids = list({c.source_id for c in cited_chunks})

            if cited_chunks:
                justification_parts = []
                for chunk in cited_chunks:
                    src = sources_by_id.get(chunk.source_id)
                    src_title = src.title if src else "неизвестный источник"
                    src_type = src.source_type.value if src else "n/a"
                    src_year = src.date.year if (src and src.date) else "н/д"
                    quote = chunk.text.strip().replace("\n", " ")
                    if len(quote) > 220:
                        quote = quote[:220].rsplit(" ", 1)[0] + "…"
                    justification_parts.append(
                        tpl.justification_template.format(
                            source_title=src_title,
                            source_type=src_type,
                            source_year=src_year,
                            quote=quote,
                        )
                    )
                justification = " ".join(justification_parts)
            else:
                justification = (
                    "В базе знаний пока нет источников, напрямую релевантных "
                    "запросу — гипотеза сформирована на основе общего "
                    "механизма из типовых случаев для данного класса "
                    "материалов. Рекомендуется загрузить дополнительную "
                    "литературу по теме и повторить генерацию."
                )

            jitter = lambda base: max(0.0, min(10.0, base + rng.uniform(-1.2, 1.2)))

            hyp = Hypothesis(
                problem_id=problem.id,
                text=text,
                mechanism=tpl.mechanism_ru,
                assumptions=list(tpl.assumptions),
                justification=justification,
                cited_source_ids=cited_source_ids,
                entity_ids=[],
                score_novelty=jitter(tpl.base_novelty),
                score_business_impact=jitter(tpl.base_business_impact),
                score_feasibility=jitter(tpl.base_feasibility),
                score_risk=jitter(tpl.base_risk),
            )
            hypotheses.append(hyp)
            output_text_total += text + justification + tpl.mechanism_ru

        elapsed = time.perf_counter() - t0
        stats = GenerationCallStats(
            model=self.model_name,
            input_tokens=_estimate_tokens(input_text_for_estimate),
            output_tokens=_estimate_tokens(output_text_total),
            cached_tokens=0,
            tool_tokens=0,
            cost_usd=round(
                _estimate_tokens(input_text_for_estimate) / 1000 * _MOCK_PRICE_PER_1K_INPUT_USD
                + _estimate_tokens(output_text_total) / 1000 * _MOCK_PRICE_PER_1K_OUTPUT_USD,
                6,
            ),
            attempts_to_valid_json=attempts,
            success_on_first_attempt=(attempts == 1),
            generation_time_sec=round(elapsed, 4),
            is_mock=True,
        )
        return hypotheses, stats

    def extract_entities(
        self,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> list[Entity]:
        """Очень простое (мок) извлечение сущностей: по ключевым словам из
        текста чанков. Не претендует на качество NER реального LLM — это
        заглушка, реализующая тот же контракт (список Entity, валидный по
        schemas.py), чтобы retrieval/UI могли строить граф связей (п.8 ТЗ)."""
        keyword_types = {
            "сталь": EntityType.material,
            "сплав": EntityType.material,
            "titan": EntityType.material,
            "титан": EntityType.material,
            "алюмин": EntityType.material,
            "жаропрочност": EntityType.property,
            "коррозион": EntityType.property,
            "прочност": EntityType.property,
            "твёрдост": EntityType.property,
            "твердост": EntityType.property,
            "пластичн": EntityType.property,
            "термообработ": EntityType.process,
            "закалк": EntityType.process,
            "отпуск": EntityType.process,
            "легирован": EntityType.process,
            "температур": EntityType.parameter,
            "скорост": EntityType.parameter,
        }

        found: dict[str, Entity] = {}
        for chunk in chunks:
            lowered = chunk.text.lower()
            for keyword, etype in keyword_types.items():
                if keyword in lowered:
                    key = keyword
                    if key not in found:
                        found[key] = Entity(name=keyword, type=etype, source_ids=[])
                    if chunk.source_id not in found[key].source_ids:
                        found[key].source_ids.append(chunk.source_id)
        return list(found.values())


# ---------------------------------------------------------------------------
# YandexLLMClient — заготовка для реального провайдера (НЕ РЕАЛИЗОВАНО)
# ---------------------------------------------------------------------------


class YandexLLMClient(LLMClient):
    """Заготовка клиента для реального LLM-провайдера (Yandex AI Studio,
    Anthropic или иного). НЕ ВЫЗЫВАЕТ никакой сети — оба метода бросают
    NotImplementedError, пока пользователь не реализует их сам.

    Как подключить (см. также README.md → "Как подключить реальный LLM"):
      1. Получить API-ключ у выбранного провайдера (например, Yandex AI
         Studio: https://yandex.cloud/ru/docs/foundation-models/ или
         Anthropic: https://docs.claude.com/).
      2. Положить ключ в .env, например YANDEX_API_KEY=... (или
         ANTHROPIC_API_KEY=..., если выбран Claude — переменная уже
         заготовлена в env.example).
      3. Установить LLM_PROVIDER=yandex (или другое имя провайдера) в .env
         — src/config.py и src/llm/factory.py (см. get_llm_client) должны
         тогда вернуть экземпляр этого класса вместо MockLLMClient.
      4. Реализовать тело generate_hypotheses и extract_entities ниже:
         - собрать системный промпт из problem + chunks (см. пример
           структуры промпта в docstring метода);
         - вызвать API провайдера с structured output / function calling,
           чтобы результат сразу парсился в list[Hypothesis] / list[Entity]
           (используйте `Hypothesis.model_json_schema()` /
           `Entity.model_json_schema()` как schema для structured output);
         - заполнить GenerationCallStats реальными данными об использовании
           токенов и стоимости из ответа API (обычно поле usage в ответе);
         - НЕ забыть is_mock=False.
    """

    model_name = "yandexgpt/not-configured"

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = api_key
        if model_name:
            self.model_name = model_name

    def generate_hypotheses(
        self,
        problem: TargetProblem,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
        top_k: int,
    ) -> tuple[list[Hypothesis], GenerationCallStats]:
        """
        Пример структуры запроса (НЕ выполняется, только для ориентира):

            system_prompt = build_system_prompt(problem)  # ограничения, домен
            user_prompt = build_user_prompt(problem, chunks, top_k)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[...],
                response_format={"type": "json_schema", "json_schema": Hypothesis.model_json_schema()},
            )
            # распарсить response -> list[Hypothesis], заполнить GenerationCallStats
            # из response.usage (input/output/cached tokens), is_mock=False

        Документация Yandex Foundation Models:
        https://yandex.cloud/ru/docs/foundation-models/
        """
        raise NotImplementedError(
            "YandexLLMClient.generate_hypotheses не реализован. Это ожидаемое "
            "поведение: пользователь ещё не подключил реальный LLM-провайдер. "
            "См. README.md → 'Как подключить реальный LLM'. Для демо и "
            "тестирования используйте LLM_PROVIDER=mock (MockLLMClient)."
        )

    def extract_entities(
        self,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> list[Entity]:
        raise NotImplementedError(
            "YandexLLMClient.extract_entities не реализован. См. README.md → "
            "'Как подключить реальный LLM'."
        )
