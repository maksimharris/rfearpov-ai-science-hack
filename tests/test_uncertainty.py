from uuid import uuid4

from models.schemas import Hypothesis, Source, SourceType
from src.ranking.uncertainty import annotate_uncertainty, estimate_uncertainty


def make_source(trust_weight: float) -> Source:
    return Source(title="s", source_type=SourceType.article, language="ru", trust_weight=trust_weight)


def make_hypothesis(cited_source_ids) -> Hypothesis:
    return Hypothesis(
        problem_id=uuid4(),
        text="t",
        mechanism="m",
        justification="j",
        cited_source_ids=cited_source_ids,
        score_novelty=5,
        score_business_impact=5,
        score_feasibility=5,
        score_risk=5,
    )


def test_no_sources_gives_high_uncertainty():
    h = make_hypothesis([])
    assert estimate_uncertainty(h, {}) == 0.9


def test_more_trusted_sources_reduce_uncertainty():
    s1 = make_source(0.9)
    s2 = make_source(0.9)
    s3 = make_source(0.9)
    sources_by_id = {s1.id: s1, s2.id: s2, s3.id: s3}

    one_source = estimate_uncertainty(make_hypothesis([s1.id]), sources_by_id)
    three_sources = estimate_uncertainty(make_hypothesis([s1.id, s2.id, s3.id]), sources_by_id)

    assert three_sources < one_source


def test_annotate_uncertainty_sets_recommendation():
    s1 = make_source(0.5)
    hyps = [make_hypothesis([s1.id])]
    annotate_uncertainty(hyps, {s1.id: s1})

    assert hyps[0].uncertainty is not None
    assert hyps[0].verification_recommendation
