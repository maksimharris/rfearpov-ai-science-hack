"""
src/llm/client.py

Слой абстракции над LLM-провайдером (ТЗ v2, раздел 4).

С версии v2 ограничение на реальный вызов LLM СНЯТО — пользователь
предоставил рабочий ключ Yandex AI Studio. YandexLLMClient делает
реальные сетевые вызовы (OpenAI-совместимый Responses API). MockLLMClient
остаётся полностью рабочим и поддерживается для тестов/CI/локальной
отладки без расхода токенов — переключение через LLM_PROVIDER=mock.

Контракт (ТЗ v2, раздел 4.2): generate_hypotheses(request, chunks,
sources_by_id) -> (GenerationResponse, GenerationCallStats). Возврат
GenerationCallStats отдельно от GenerationResponse — осознанное отклонение
от буквальной сигнатуры в тексте ТЗ (там указано "-> GenerationResponse"):
токены/стоимость/число попыток нужны для лога метрик (раздел 5), но не
являются частью доменного контракта ответа генерации, поэтому вынесены в
отдельную структуру, как и в v1. См. docs/decisions.md.
"""

from __future__ import annotations

import abc
import json
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

from models.schemas import (
    Chunk,
    ContradictionOrGap,
    GenerationRequest,
    GenerationResponse,
    Hypothesis,
    Source,
    VerificationStep,
)
from src.input_processing.problem_parser import detect_problem_language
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
    cost_rub: float = 0.0
    attempts_to_valid_json: int = 1
    success_on_first_attempt: bool = True
    generation_time_sec: float = 0.0
    is_mock: bool = True


class LLMClient(abc.ABC):
    """Абстрактный интерфейс LLM-клиента."""

    @abc.abstractmethod
    def generate_hypotheses(
        self,
        request: GenerationRequest,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> tuple[GenerationResponse, GenerationCallStats]:
        """Провести полный 5-этапный анализ (ТЗ v2, раздел 3d, Приложение A)
        и вернуть GenerationResponse + метрики вызова для лога."""
        raise NotImplementedError


_INSUFFICIENT_WARNING = {
    "ru": "Недостаточно релевантных источников по запросу: в базе знаний нет (или почти нет) документов по теме «{prop}»/«{obj}». Загрузите документы по теме или запросите гипотетическую версию.",
    "en": 'Not enough relevant sources for this query: the knowledge base has little or no material on "{prop}"/"{obj}". Upload relevant documents or request a speculative version.',
    "zh": "与该查询相关的文献不足：知识库中几乎没有关于「{prop}」/「{obj}」的资料。请上传相关文献，或请求生成推测性版本。",
}

_SPECULATIVE_PREFIX = {
    "ru": "Гипотеза сформирована без достаточной опоры на источники ввиду их нехватки: ",
    "en": "This hypothesis was formed without sufficient support from sources, due to a lack of relevant literature: ",
    "zh": "由于缺乏足够的相关文献支持，本假设在没有充分文献依据的情况下形成：",
}

_DOMAIN_DESCRIPTION_TEMPLATE = {
    "ru": "Проанализировано источников: {n}. Тема: «{prop}» применительно к «{obj}». {snippet}",
    "en": 'Analyzed {n} source(s). Topic: "{prop}" as applied to "{obj}". {snippet}',
    "zh": "已分析文献{n}篇。主题:「{obj}」的「{prop}」。{snippet}",
}
_DOMAIN_DESCRIPTION_SPECULATIVE = {
    "ru": "Релевантных источников в базе знаний не найдено — раздел сформирован на основе общих знаний домена металлургии/химии, без опоры на конкретные документы.",
    "en": "No relevant sources were found in the knowledge base — this section is based on general metallurgy/chemistry domain knowledge, not specific documents.",
    "zh": "知识库中未找到相关文献——本部分基于冶金/化学领域的一般知识，而非具体文献。",
}
_SNIPPET_JOIN_LEAD = {"ru": "Источники: ", "en": "Sources: ", "zh": "文献来源："}

_ASSUMPTIONS_CONTEXT = {
    "ru": [
        "Базовый состав/условия процесса для «{obj}» не содержат примесей или отклонений, критично влияющих на предложенные механизмы",
        "Предложенные механизмы применимы в диапазоне условий, типичном для промышленной, а не только лабораторной эксплуатации",
    ],
    "en": [
        'The baseline composition/process conditions for "{obj}" contain no impurities or deviations that would critically affect the proposed mechanisms',
        "The proposed mechanisms are applicable in conditions typical of industrial, not only laboratory, operation",
    ],
    "zh": [
        "「{obj}」的基础成分/工艺条件不含会严重影响所提机制的杂质或偏差",
        "所提机制适用于工业运行的典型条件，而不仅限于实验室条件",
    ],
}

_GAP_DESCRIPTION = {
    "ru": "Источники не описывают одновременное применение нескольких предложенных механизмов для «{obj}» — это пробел в текущей базе знаний.",
    "en": 'The sources do not describe combined application of the proposed mechanisms for "{obj}" — a gap in the current knowledge base.',
    "zh": "现有文献未描述针对「{obj}」同时应用多种所提机制的情况——这是当前知识库中的一个空白。",
}

_JUSTIFICATION_LEAD = {
    "ru": "Источник «{title}» ({type}, {year}): «{quote}».",
    "en": 'Source "{title}" ({type}, {year}): "{quote}".',
    "zh": "来源《{title}》（{type}, {year}）：「{quote}」。",
}


_TOKENS_PER_CHAR = 1 / 3.2
_MOCK_PRICE_RUB_PER_1K_INPUT = 0.2
_MOCK_PRICE_RUB_PER_1K_OUTPUT = 0.2


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) * _TOKENS_PER_CHAR))


class MockLLMClient(LLMClient):
    """Локальная имитация LLM для генерации гипотез по металлургии/химии
    (ТЗ v2). Не делает сетевых вызовов."""

    model_name = "mock-materials-chemistry-hypothesis-v2"

    def generate_hypotheses(
        self,
        request: GenerationRequest,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> tuple[GenerationResponse, GenerationCallStats]:
        t0 = time.perf_counter()
        problem = request.problem
        lang = _md.resolve_lang(detect_problem_language(problem))

        if not chunks and not request.allow_speculative:
            response = GenerationResponse(
                problem_id=problem.id,
                request_id=uuid4(),
                domain_description="",
                assumptions_and_context=[],
                contradictions_and_gaps=[],
                sufficient_sources=False,
                hypotheses=[],
                warnings=[
                    _INSUFFICIENT_WARNING[lang].format(
                        prop=problem.target_property, obj=problem.target_object
                    )
                ],
            )
            elapsed = time.perf_counter() - t0
            stats = GenerationCallStats(
                model=self.model_name,
                input_tokens=_estimate_tokens(problem.raw_text),
                output_tokens=_estimate_tokens(response.warnings[0]),
                generation_time_sec=round(elapsed, 4),
                is_mock=True,
            )
            return response, stats

        speculative = not chunks and request.allow_speculative

        rng = _md.make_rng(f"{problem.id}:{len(chunks)}:{speculative}")
        n_hyp = min(request.top_k_hypotheses, max(3, min(6, request.top_k_hypotheses or 6)))
        n_hyp = max(3, min(n_hyp, 6))
        domain_hint = _md.classify_domain(
            problem.raw_text, problem.target_property, problem.target_object, problem.domain or ""
        )
        archetypes = _md.pick_archetypes(rng, n_hyp, lang, domain_hint)

        hypotheses: list[Hypothesis] = []
        output_text_total = ""
        distinct_source_ids: set[UUID] = set()

        for archetype in archetypes:
            agent = _md.pick_agent(rng, lang, archetype.domain)
            method = _md.pick_method(rng, lang, archetype.domain)
            direction_verb = _md.direction_verb(problem.direction, lang)

            text = archetype.text_template.format(
                target_object=problem.target_object,
                target_property=problem.target_property,
                direction_verb=direction_verb,
                agent=agent,
                method=method,
            )
            mechanism = archetype.mechanism

            if speculative:
                justification = _SPECULATIVE_PREFIX[lang] + text
                cited_source_ids: list[UUID] = []
            else:
                cited_chunks = rng.sample(chunks, k=min(2, len(chunks)))
                cited_source_ids = list({c.source_id for c in cited_chunks})
                distinct_source_ids.update(cited_source_ids)
                parts = []
                for chunk in cited_chunks:
                    src = sources_by_id.get(chunk.source_id)
                    title = src.title if src else "?"
                    stype = src.source_type.value if src else "n/a"
                    year = src.date.year if (src and src.date) else "n/a"
                    quote = chunk.text.strip().replace("\n", " ")
                    if len(quote) > 220:
                        quote = quote[:220].rsplit(" ", 1)[0] + "…"
                    parts.append(
                        _JUSTIFICATION_LEAD[lang].format(title=title, type=stype, year=year, quote=quote)
                    )
                justification = " ".join(parts)

            verification_plan = [
                VerificationStep(
                    step_number=i + 1,
                    description=step.description.format(
                        target_object=problem.target_object,
                        target_property=problem.target_property,
                        agent=agent,
                        method=method,
                    ),
                    required_resources=[
                        r.format(agent=agent, method=method) for r in step.required_resources
                    ],
                    success_criteria=step.success_criteria.format(
                        target_property=problem.target_property
                    ),
                    failure_criteria=step.failure_criteria,
                )
                for i, step in enumerate(archetype.verification_steps)
            ]

            jitter = lambda base: max(0.0, min(10.0, base + rng.uniform(-1.2, 1.2)))
            novelty, business, feasibility, risk = _md.BASE_SCORES[archetype.key]

            hyp = Hypothesis(
                problem_id=problem.id,
                hypothesis_type="speculative" if speculative else "evidence_based",
                text=text,
                mechanism=mechanism,
                assumptions=[a.format(obj=problem.target_object) if "{obj}" in a else a for a in archetype.assumptions],
                justification=justification,
                cited_source_ids=cited_source_ids,
                mentioned_entity_names=list(dict.fromkeys([problem.target_object, problem.target_property, agent])),
                score_novelty=jitter(novelty),
                score_business_impact=jitter(business),
                score_feasibility=jitter(feasibility),
                score_risk=jitter(risk),
                verification_plan=verification_plan,
            )
            hypotheses.append(hyp)
            output_text_total += text + justification + mechanism

        if speculative:
            domain_description = _DOMAIN_DESCRIPTION_SPECULATIVE[lang]
            assumptions_and_context = [a.format(obj=problem.target_object) for a in _ASSUMPTIONS_CONTEXT[lang]]
            contradictions_and_gaps: list[ContradictionOrGap] = []
        else:
            titles = [sources_by_id[sid].title for sid in distinct_source_ids if sid in sources_by_id]
            snippet = (_SNIPPET_JOIN_LEAD[lang] + "; ".join(titles[:3])) if titles else ""
            domain_description = _DOMAIN_DESCRIPTION_TEMPLATE[lang].format(
                n=len(distinct_source_ids), prop=problem.target_property, obj=problem.target_object, snippet=snippet
            )
            assumptions_and_context = [a.format(obj=problem.target_object) for a in _ASSUMPTIONS_CONTEXT[lang]]
            contradictions_and_gaps = []
            if len(distinct_source_ids) >= 2:
                contradictions_and_gaps.append(
                    ContradictionOrGap(
                        type="gap",
                        description=_GAP_DESCRIPTION[lang].format(obj=problem.target_object),
                        source_ids_involved=list(distinct_source_ids)[:2],
                    )
                )

        speculative_warning = {
            "ru": "Гипотезы сгенерированы в гипотетическом (speculative) режиме без опоры на источники.",
            "en": "Hypotheses were generated in speculative mode, without support from sources.",
            "zh": "假设以推测模式生成，未依据具体文献。",
        }

        response = GenerationResponse(
            problem_id=problem.id,
            request_id=uuid4(),
            domain_description=domain_description,
            assumptions_and_context=assumptions_and_context,
            contradictions_and_gaps=contradictions_and_gaps,
            sufficient_sources=not speculative,
            hypotheses=hypotheses,
            warnings=[] if not speculative else [speculative_warning[lang]],
        )

        elapsed = time.perf_counter() - t0
        attempts = 1 if rng.random() > 0.15 else 2
        input_text_for_estimate = problem.raw_text + " ".join(c.text for c in chunks)
        stats = GenerationCallStats(
            model=self.model_name,
            input_tokens=_estimate_tokens(input_text_for_estimate),
            output_tokens=_estimate_tokens(output_text_total + domain_description),
            cached_tokens=0,
            tool_tokens=0,
            cost_rub=round(
                _estimate_tokens(input_text_for_estimate) / 1000 * _MOCK_PRICE_RUB_PER_1K_INPUT
                + _estimate_tokens(output_text_total) / 1000 * _MOCK_PRICE_RUB_PER_1K_OUTPUT,
                4,
            ),
            attempts_to_valid_json=attempts,
            success_on_first_attempt=(attempts == 1),
            generation_time_sec=round(elapsed, 4),
            is_mock=True,
        )
        return response, stats


class YandexResponseValidationError(RuntimeError):
    """Ответ Yandex AI Studio не прошёл валидацию GenerationResponse даже
    после повторных попыток."""


class YandexLLMClient(LLMClient):
    """Реальный клиент Yandex AI Studio (Qwen3-235B-A22B-FP8) через
    OpenAI-совместимый Responses API. Использует системный промпт из
    Приложения A ТЗ v2 (src/llm/yandex_prompt.py::get_system_prompt)."""

    def __init__(
        self,
        api_key: str,
        folder_id: str,
        model_name: str,
        base_url: str,
        temperature: float = 0.35,
        top_p: float = 0.8,
        max_retries: int = 2,
        max_output_tokens_base: int = 600,
        max_output_tokens_per_hypothesis: int = 700,
    ) -> None:
        if not api_key or not folder_id:
            raise ValueError(
                "YandexLLMClient требует YANDEX_CLOUD_API_KEY и YANDEX_CLOUD_FOLDER "
                "в .env (см. README -> 'Как сменить модель/провайдера')."
            )
        self.api_key = api_key
        self.folder_id = folder_id
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        self.max_output_tokens_base = max_output_tokens_base
        self.max_output_tokens_per_hypothesis = max_output_tokens_per_hypothesis

        import openai

        self._client = openai.OpenAI(api_key=api_key, base_url=base_url, project=folder_id)

    def _max_output_tokens(self, top_k_hypotheses: int) -> int:
        return self.max_output_tokens_base + self.max_output_tokens_per_hypothesis * top_k_hypotheses

    def _build_user_message(self, request: GenerationRequest, chunks: list[Chunk]) -> str:
        from src.llm.yandex_prompt import build_user_message

        return build_user_message(request, chunks)

    @staticmethod
    def _extract_json(raw_text: str) -> dict:
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
        first = text.find("{")
        last = text.rfind("}")
        if first == -1 or last == -1 or last < first:
            raise YandexResponseValidationError("В ответе модели не найден JSON-объект")
        return json.loads(text[first : last + 1])

    def generate_hypotheses(
        self,
        request: GenerationRequest,
        chunks: list[Chunk],
        sources_by_id: dict[UUID, Source],
    ) -> tuple[GenerationResponse, GenerationCallStats]:
        from src.llm.yandex_prompt import get_system_prompt

        t0 = time.perf_counter()
        system_prompt = get_system_prompt(request.top_k_hypotheses)
        user_message = self._build_user_message(request, chunks)
        max_tokens = self._max_output_tokens(request.top_k_hypotheses)

        last_error: Exception | None = None
        input_tokens = output_tokens = cached_tokens = 0
        attempts = 0
        current_input = user_message

        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            api_response = self._client.responses.create(
                model=f"gpt://{self.folder_id}/{self.model_name}",
                temperature=self.temperature,
                top_p=self.top_p,
                instructions=system_prompt,
                input=current_input,
                max_output_tokens=max_tokens,
            )
            raw_text = api_response.output_text

            usage = getattr(api_response, "usage", None)
            if usage is not None:
                input_tokens = getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0)) or 0
                output_tokens = getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0)) or 0
                cached_tokens = getattr(usage, "cached_tokens", 0) or 0

            try:
                data = self._extract_json(raw_text)
                data.setdefault("problem_id", str(request.problem.id))
                data.setdefault("request_id", str(uuid4()))
                response = GenerationResponse.model_validate(data)
                elapsed = time.perf_counter() - t0
                stats = GenerationCallStats(
                    model=self.model_name,
                    input_tokens=input_tokens or _estimate_tokens(system_prompt + user_message),
                    output_tokens=output_tokens or _estimate_tokens(raw_text),
                    cached_tokens=cached_tokens,
                    tool_tokens=0,
                    cost_rub=0.0,
                    attempts_to_valid_json=attempts,
                    success_on_first_attempt=(attempts == 1),
                    generation_time_sec=round(elapsed, 4),
                    is_mock=False,
                )
                return response, stats
            except Exception as e:
                last_error = e
                current_input = (
                    user_message
                    + "\n\n<validation_error>Предыдущий ответ не прошёл валидацию: "
                    + f"{e}. Верни ИСПРАВЛЕННЫЙ JSON, строго по описанной схеме, без пояснений "
                    + "вокруг JSON.</validation_error>"
                )

        raise YandexResponseValidationError(
            f"Ответ Yandex AI Studio не прошёл валидацию после {attempts} попыток: {last_error}"
        )
