"""
src/feedback/retraining_loop.py

ТЗ v2, раздел 3c, требование 4: обновление trust_weight источников на
основе фидбэка эксперта. Название файла — по ТЗ ("feedback/retraining_loop.py"),
хотя по сути это не полноценное ML-дообучение (явно вне scope, раздел 2/8
ТЗ), а простое инкрементальное правило: confirmed поднимает trust_weight
процитированных источников, rejected — опускает. Шаг настраивается через
.env (TRUST_WEIGHT_STEP_CONFIRM/TRUST_WEIGHT_STEP_REJECT, см. src/config.py).

Эффект на будущий retrieval — не здесь: src/retrieval/vector_store.py
использует Source.trust_weight как множитель скора релевантности при
формировании топ-k (см. apply_trust_weighting), поэтому источник с
пониженным trust_weight после серии rejected реже попадает в топ-k при
похожих запросах (проверено в tests/test_trust_weighted_retrieval.py).
"""

from __future__ import annotations

from uuid import UUID

from models.schemas import FeedbackStatus, Hypothesis
from src.config import settings
from src.storage.db import Storage


def apply_trust_weight_update(
    storage: Storage,
    hypothesis: Hypothesis,
    status: FeedbackStatus,
) -> None:
    """Обновляет trust_weight всех источников, процитированных в
    hypothesis.cited_source_ids, по факту confirmed/rejected."""
    if status not in (FeedbackStatus.confirmed, FeedbackStatus.rejected):
        return
    if not hypothesis.cited_source_ids:
        return

    delta = (
        settings.trust_weight_step_confirm
        if status == FeedbackStatus.confirmed
        else settings.trust_weight_step_reject
    )

    sources = storage.get_sources_by_ids(hypothesis.cited_source_ids)
    for source in sources.values():
        source.trust_weight = max(0.0, min(1.0, source.trust_weight + delta))
        storage.save_source(source)
