"""
src/ingestion/parsers.py

Определение языка документа/проблемы (ТЗ v2, раздел 3b): без отдельного
модуля перевода — достаточно знать язык, чтобы (а) писать его в
Source.language и (б) требовать от LLM/мока отвечать на языке запроса.
Retrieval кросс-язычный за счёт самой мультиязычной embedding-модели, не
за счёт этого модуля.
"""

from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

_SUPPORTED = {"ru", "en", "zh-cn", "zh-tw", "zh"}

# langdetect ненадёжен на коротких CJK-текстах (часто путает китайский с
# корейским/японским). ТЗ v2 требует поддержку именно ru/en/zh, поэтому при
# наличии заметной доли символов CJK Unicode-блока сразу возвращаем "zh".
_CJK_RE = re.compile("[一-鿿]")


def detect_language(text: str, default: str = "ru") -> str:
    """Возвращает код языка ('ru'/'en'/'zh'/...). При коротком/неоднозначном
    тексте или ошибке детектора возвращает default, а не падает."""
    text = (text or "").strip()
    if len(text) < 3:
        return default

    cjk_chars = len(_CJK_RE.findall(text))
    if cjk_chars > 0 and cjk_chars / max(1, len(text)) > 0.15:
        return "zh"

    try:
        code = detect(text)
    except LangDetectException:
        return default

    if code.startswith("zh"):
        return "zh"
    return code
