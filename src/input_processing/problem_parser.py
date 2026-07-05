"""
src/input_processing/problem_parser.py

ТЗ v2, раздел 3b, п.3: определяет язык TargetProblem — ответ LLM/мока
должен генерироваться на этом языке (в том числе если найденные источники
на другом языке — retrieval кросс-язычный, но ответ пользователю обязан
быть на языке его запроса).
"""

from __future__ import annotations

from models.schemas import TargetProblem
from src.ingestion.parsers import detect_language


def detect_problem_language(problem: TargetProblem) -> str:
    """Определяет язык проблемы по совокупности текстовых полей (raw_text
    обычно самый длинный и надёжный сигнал, остальные поля — на случай
    короткого raw_text)."""
    combined = " ".join(
        filter(
            None,
            [
                problem.raw_text,
                problem.target_property,
                problem.target_object,
                problem.constraint_text,
            ],
        )
    )
    return detect_language(combined, default="ru")


_LANGUAGE_NAMES = {"ru": "русский", "en": "английский", "zh": "китайский"}


def language_name_ru(code: str) -> str:
    return _LANGUAGE_NAMES.get(code, code)
