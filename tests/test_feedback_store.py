from uuid import uuid4

import pytest

from models.schemas import FeedbackStatus, Hypothesis, Source, SourceType
from src.feedback.feedback_store import HypothesisNotFoundError, record_feedback
from src.storage.db import Storage


@pytest.fixture()
def storage(tmp_path) -> Storage:
    return Storage(db_path=str(tmp_path / "test_storage.db"))


def test_record_feedback_confirmed_raises_trust_weight(storage):
    source = Source(title="s", source_type=SourceType.article, language="ru", trust_weight=0.5)
    storage.save_source(source)

    hyp = Hypothesis(
        problem_id=uuid4(),
        text="t",
        mechanism="m",
        justification="j",
        cited_source_ids=[source.id],
        score_novelty=5,
        score_business_impact=5,
        score_feasibility=5,
        score_risk=5,
    )
    storage.save_hypotheses([hyp])

    updated_hyp, entry = record_feedback(
        storage, hypothesis_id=hyp.id, status=FeedbackStatus.confirmed, comment="ок"
    )

    assert updated_hyp.feedback_status == FeedbackStatus.confirmed
    assert updated_hyp.expert_comment == "ок"

    updated_source = storage.get_sources_by_ids([source.id])[source.id]
    assert updated_source.trust_weight > 0.5


def test_record_feedback_rejected_lowers_trust_weight(storage):
    source = Source(title="s", source_type=SourceType.article, language="ru", trust_weight=0.5)
    storage.save_source(source)
    hyp = Hypothesis(
        problem_id=uuid4(),
        text="t",
        mechanism="m",
        justification="j",
        cited_source_ids=[source.id],
        score_novelty=5,
        score_business_impact=5,
        score_feasibility=5,
        score_risk=5,
    )
    storage.save_hypotheses([hyp])

    record_feedback(storage, hypothesis_id=hyp.id, status=FeedbackStatus.rejected)

    updated_source = storage.get_sources_by_ids([source.id])[source.id]
    assert updated_source.trust_weight < 0.5


def test_record_feedback_unknown_hypothesis_raises(storage):
    with pytest.raises(HypothesisNotFoundError):
        record_feedback(storage, hypothesis_id=uuid4(), status=FeedbackStatus.confirmed)
