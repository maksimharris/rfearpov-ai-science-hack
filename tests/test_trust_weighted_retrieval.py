"""
ТЗ v2, раздел 3c, требование 4: "после серии rejected по гипотезам с одним
источником этот источник реже попадает в топ-k при похожих запросах" —
проверяется здесь на чистой функции apply_trust_weighting, без реальной
embedding-модели/Chroma (см. src/retrieval/vector_store.py).
"""

from uuid import uuid4

from src.retrieval.vector_store import RetrievedChunk, apply_trust_weighting


def make_chunk(source_id, distance: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        source_id=source_id,
        chunk_index=0,
        text="текст",
        distance=distance,
    )


def test_low_trust_source_drops_out_of_top_k():
    trusted_source = uuid4()
    untrusted_source = uuid4()

    candidates = [
        make_chunk(untrusted_source, distance=0.05),  # ближе всех по косинусу
        make_chunk(trusted_source, distance=0.15),
        make_chunk(trusted_source, distance=0.20),
    ]

    # untrusted_source систематически отклонялась экспертом -> низкий trust_weight
    trust_weights = {trusted_source: 1.0, untrusted_source: 0.1}

    top_2 = apply_trust_weighting(candidates, trust_weights, top_k=2)

    assert all(c.source_id == trusted_source for c in top_2), (
        "источник с низким trust_weight не должен вытеснять более доверенные "
        "источники из топ-k, даже если он ближе по чистой косинусной дистанции"
    )


def test_equal_trust_falls_back_to_distance_order():
    source_a = uuid4()
    source_b = uuid4()
    candidates = [make_chunk(source_a, distance=0.3), make_chunk(source_b, distance=0.1)]

    result = apply_trust_weighting(candidates, trust_weights=None, top_k=2)

    assert result[0].source_id == source_b  # меньше дистанция -> выше relevance_score


def test_unknown_source_defaults_to_trust_weight_one():
    known = uuid4()
    unknown = uuid4()
    candidates = [make_chunk(known, distance=0.2), make_chunk(unknown, distance=0.2)]

    result = apply_trust_weighting(candidates, trust_weights={known: 0.5}, top_k=2)

    # unknown (trust_weight по умолчанию 1.0) должен ранжироваться выше known (0.5)
    assert result[0].source_id == unknown
