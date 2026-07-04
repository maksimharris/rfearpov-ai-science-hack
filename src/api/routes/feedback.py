from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from models.schemas import FeedbackEntry, Hypothesis
from src.api.dependencies import storage_dependency
from src.feedback.feedback_store import HypothesisNotFoundError, record_feedback
from src.metrics import metrics_log
from src.storage.db import Storage

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=Hypothesis)
def submit_feedback(
    entry: FeedbackEntry,
    storage: Storage = Depends(storage_dependency),
) -> Hypothesis:
    try:
        hypothesis, _saved_entry = record_feedback(
            storage,
            hypothesis_id=entry.hypothesis_id,
            status=entry.status,
            comment=entry.comment,
            expert_name=entry.expert_name,
        )
    except HypothesisNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    if hypothesis.request_id is not None:
        metrics_log.recompute_feedback_counts(hypothesis.request_id, storage)

    return hypothesis
