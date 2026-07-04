"""
src/feedback/feedback_store.py

Приём обратной связи эксперта по гипотезе (подтверждена/отклонена) и
обновление feedback_status/expert_comment гипотезы. Также реализует
требование п.14 продукта (упомянуто в docstring Source.trust_weight):
подтверждение гипотезы немного повышает доверие к процитированным
источникам, отклонение — немного понижает.

Полноценное "дообучение на фидбэке" явно вне scope этой сессии (раздел 2
ТЗ для Claude Code: "достаточно, чтобы фидбэк сохранялся и повышал
trust_weight источника") — здесь простое инкрементальное правило, не ML.
"""

from __future__ import annotations

from uuid import UUID

from models.schemas import FeedbackEntry, FeedbackStatus, Hypothesis
from src.storage.db import Storage

TRUST_WEIGHT_DELTA_ON_CONFIRM = 0.05
TRUST_WEIGHT_DELTA_ON_REJECT = -0.03


class HypothesisNotFoundError(LookupError):
    pass


def record_feedback(
    storage: Storage,
    hypothesis_id: UUID,
    status: FeedbackStatus,
    comment: str | None = None,
    expert_name: str | None = None,
) -> tuple[Hypothesis, FeedbackEntry]:
    hypothesis = storage.get_hypothesis(hypothesis_id)
    if hypothesis is None:
        raise HypothesisNotFoundError(f"Гипотеза {hypothesis_id} не найдена")

    entry = FeedbackEntry(
        hypothesis_id=hypothesis_id,
        status=status,
        comment=comment,
        expert_name=expert_name,
    )
    storage.save_feedback(entry)

    hypothesis.feedback_status = status
    hypothesis.expert_comment = comment
    storage.update_hypothesis(hypothesis)

    if status in (FeedbackStatus.confirmed, FeedbackStatus.rejected) and hypothesis.cited_source_ids:
        delta = (
            TRUST_WEIGHT_DELTA_ON_CONFIRM
            if status == FeedbackStatus.confirmed
            else TRUST_WEIGHT_DELTA_ON_REJECT
        )
        sources = storage.get_sources_by_ids(hypothesis.cited_source_ids)
        for source in sources.values():
            source.trust_weight = max(0.0, min(1.0, source.trust_weight + delta))
            storage.save_source(source)

    return hypothesis, entry
