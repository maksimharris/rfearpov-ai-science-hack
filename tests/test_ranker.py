from uuid import uuid4

from models.schemas import Hypothesis, RankingWeights
from src.ranking.ranker import compute_final_rank_score, rank_hypotheses


def make_hypothesis(**scores) -> Hypothesis:
    defaults = dict(score_novelty=5.0, score_business_impact=5.0, score_feasibility=5.0, score_risk=5.0)
    defaults.update(scores)
    return Hypothesis(
        problem_id=uuid4(),
        text="Тестовая гипотеза",
        mechanism="Тестовый механизм",
        justification="Тестовое обоснование",
        **defaults,
    )


def test_compute_final_rank_score_within_bounds():
    weights = RankingWeights()
    h = make_hypothesis(score_novelty=10, score_business_impact=10, score_feasibility=10, score_risk=0)
    score = compute_final_rank_score(h, weights)
    assert 0.0 <= score <= 10.0


def test_higher_risk_lowers_score():
    weights = RankingWeights(novelty=0.25, business_impact=0.35, feasibility=0.25, risk=0.15)
    low_risk = make_hypothesis(score_risk=0)
    high_risk = make_hypothesis(score_risk=10)

    assert compute_final_rank_score(low_risk, weights) > compute_final_rank_score(high_risk, weights)


def test_rank_hypotheses_sorts_descending_and_sets_score():
    weights = RankingWeights()
    hyps = [
        make_hypothesis(score_business_impact=2),
        make_hypothesis(score_business_impact=9),
        make_hypothesis(score_business_impact=5),
    ]
    ranked = rank_hypotheses(hyps, weights)

    scores = [h.final_rank_score for h in ranked]
    assert scores == sorted(scores, reverse=True)
    assert all(s is not None for s in scores)


def test_zero_total_weight_gives_zero_score():
    weights = RankingWeights(novelty=0, business_impact=0, feasibility=0, risk=0)
    h = make_hypothesis()
    assert compute_final_rank_score(h, weights) == 0.0
