"""
src/ranking/ranker.py

Ранжирование гипотез по критериям с настраиваемыми пользователем весами
(RankingWeights из models/schemas.py, п.7 ТЗ продукта). Работает над уже
сгенерированными гипотезами (LLM или мок — ranker'у всё равно, он видит
только числовые score_* поля Hypothesis).
"""

from __future__ import annotations

from models.schemas import Hypothesis, RankingWeights


def _weights_sum(weights: RankingWeights) -> float:
    return weights.novelty + weights.business_impact + weights.feasibility + weights.risk


def compute_final_rank_score(hypothesis: Hypothesis, weights: RankingWeights) -> float:
    """Взвешенный скор 0-10: risk учитывается с обратным знаком (выше риск —
    ниже итоговый скор). Нормализуется на сумму весов, чтобы шкала
    оставалась в диапазоне 0-10 независимо от того, насколько
    пользователь "перегрузил" веса."""
    total_weight = _weights_sum(weights)
    if total_weight <= 0:
        return 0.0

    positive = (
        weights.novelty * hypothesis.score_novelty
        + weights.business_impact * hypothesis.score_business_impact
        + weights.feasibility * hypothesis.score_feasibility
    )
    risk_penalty = weights.risk * hypothesis.score_risk

    raw = (positive - risk_penalty) / total_weight
    return max(0.0, min(10.0, raw))


def rank_hypotheses(
    hypotheses: list[Hypothesis],
    weights: RankingWeights,
) -> list[Hypothesis]:
    """Проставляет final_rank_score каждой гипотезе и возвращает список,
    отсортированный по убыванию скора (мутирует объекты на месте, как и
    ожидается от "модуля ranking/ranker.py" из docstring Hypothesis)."""
    for h in hypotheses:
        h.final_rank_score = compute_final_rank_score(h, weights)
    return sorted(hypotheses, key=lambda h: (h.final_rank_score or 0.0), reverse=True)
