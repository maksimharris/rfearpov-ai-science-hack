"""
src/ranking/uncertainty.py

Оценка неопределённости гипотезы (0 — уверенно, 1 — очень неопределённо) на
основе согласованности и доверия к источникам, на которые она ссылается, и
рекомендация по эксперименту для верификации.

Эвристика (документирована как архитектурное решение в docs/decisions.md,
т.к. в ТЗ не задана конкретная формула):
  - 0 процитированных источников -> максимальная неопределённость (0.9);
  - иначе uncertainty = 1 - (среднее trust_weight источников) * "бонус"
    за число независимых источников (насыщается при 3+).
"""

from __future__ import annotations

from uuid import UUID

from models.schemas import Hypothesis, Source

_NO_SOURCES_UNCERTAINTY = 0.9
_SATURATION_SOURCE_COUNT = 3


def estimate_uncertainty(hypothesis: Hypothesis, sources_by_id: dict[UUID, Source]) -> float:
    cited = [sources_by_id[sid] for sid in hypothesis.cited_source_ids if sid in sources_by_id]
    if not cited:
        return _NO_SOURCES_UNCERTAINTY

    avg_trust = sum(s.trust_weight for s in cited) / len(cited)
    coverage_bonus = min(1.0, len(cited) / _SATURATION_SOURCE_COUNT)
    confidence = avg_trust * coverage_bonus
    uncertainty = 1.0 - confidence
    return max(0.0, min(1.0, uncertainty))


def build_verification_recommendation(hypothesis: Hypothesis, uncertainty: float) -> str:
    if uncertainty >= 0.7:
        urgency = (
            "Гипотеза слабо подкреплена источниками — рекомендуется провести "
            "полноценный лабораторный эксперимент перед принятием решения, "
            "а также поискать дополнительную литературу по теме."
        )
    elif uncertainty >= 0.4:
        urgency = (
            "Рекомендуется провести ограниченный пилотный эксперимент "
            "(1-2 образца/партии) для проверки основного эффекта перед "
            "масштабированием."
        )
    else:
        urgency = (
            "Источники достаточно согласованы — можно переходить к "
            "верификационному эксперименту по стандартной методике для "
            "данного класса материалов."
        )
    return f"{urgency} Проверяемый механизм: {hypothesis.mechanism}"


def annotate_uncertainty(
    hypotheses: list[Hypothesis],
    sources_by_id: dict[UUID, Source],
) -> list[Hypothesis]:
    for h in hypotheses:
        u = estimate_uncertainty(h, sources_by_id)
        h.uncertainty = u
        h.verification_recommendation = build_verification_recommendation(h, u)
    return hypotheses
