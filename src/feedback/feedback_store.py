"""
src/feedback/feedback_store.py

Приём обратной связи эксперта по гипотезе (подтверждена/отклонена) и
обновление feedback_status/expert_comment гипотезы (ТЗ v2, раздел 3c,
требование 4). Обновление trust_weight источников вынесено в
src/feedback/retraining_loop.py (по названию файла из ТЗ).
"""

from __future__ import annotations

from uuid import UUID

from models.schemas import FeedbackEntry, FeedbackStatus, Hypothesis
from src.feedback.retraining_loop import apply_trust_weight_update
from src.storage.db import Storage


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

    apply_trust_weight_update(storage, hypothesis, status)

    return hypothesis, entry
