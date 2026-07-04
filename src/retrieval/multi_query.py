"""
src/retrieval/multi_query.py

Генерация нескольких вариантов поискового запроса из TargetProblem —
классический multi-query retrieval, повышающий recall при поиске по
векторной БД. Реализовано БЕЗ обращения к LLM (это чисто retrieval-слой,
раздел 2 ТЗ требует, чтобы retrieval реально работал, а не был замокан;
LLM здесь не нужен — вариативность запросов строится из уже структурированных
полей TargetProblem).
"""

from __future__ import annotations

from models.schemas import TargetProblem
from src.config import settings


def build_query_variants(problem: TargetProblem, count: int | None = None) -> list[str]:
    """Строит до `count` вариантов текстового запроса для retrieval,
    каждый акцентирует разные поля проблемы: базовый (raw_text), по
    целевому свойству+объекту, по ограничениям/материалам, по домену."""
    count = count or settings.multi_query_count

    candidates: list[str] = []

    candidates.append(problem.raw_text.strip())

    property_object_query = f"{problem.target_property} {problem.target_object}".strip()
    if problem.target_value:
        property_object_query += f" {problem.target_value}"
    candidates.append(property_object_query)

    if problem.constraints.available_materials:
        candidates.append(
            f"{problem.target_object} {problem.target_property} "
            f"{' '.join(problem.constraints.available_materials)}"
        )

    if problem.domain:
        candidates.append(f"{problem.domain} {problem.target_property} {problem.target_object}")

    if problem.constraint_text:
        candidates.append(f"{problem.target_object} {problem.constraint_text}")

    # убираем пустые/дублирующиеся варианты, сохраняя порядок
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        c = c.strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)

    return unique[:count] if unique else [problem.target_property or problem.raw_text]
