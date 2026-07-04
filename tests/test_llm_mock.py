from uuid import uuid4

from models.schemas import Chunk, Direction, Source, SourceType, TargetProblem
from src.llm.client import MockLLMClient


def make_problem() -> TargetProblem:
    return TargetProblem(
        raw_text="Нужно повысить жаропрочность лопаток турбины",
        target_property="жаропрочность",
        target_object="жаропрочный сплав",
        direction=Direction.increase,
    )


def make_chunks_and_sources() -> tuple[list[Chunk], dict]:
    source = Source(
        title="Тестовый источник",
        source_type=SourceType.article,
        language="ru",
        trust_weight=0.8,
    )
    chunks = [
        Chunk(source_id=source.id, text="Ниобий образует дисперсные карбонитриды.", chunk_index=0),
        Chunk(source_id=source.id, text="Термообработка влияет на структуру стали.", chunk_index=1),
    ]
    return chunks, {source.id: source}


def test_generate_hypotheses_returns_valid_schema_objects():
    client = MockLLMClient()
    problem = make_problem()
    chunks, sources_by_id = make_chunks_and_sources()

    hypotheses, stats = client.generate_hypotheses(problem, chunks, sources_by_id, top_k=5)

    assert 3 <= len(hypotheses) <= 5
    for h in hypotheses:
        assert h.problem_id == problem.id
        assert h.text and h.mechanism and h.justification
        assert 0 <= h.score_novelty <= 10
        assert 0 <= h.score_business_impact <= 10
        assert 0 <= h.score_feasibility <= 10
        assert 0 <= h.score_risk <= 10

    assert stats.is_mock is True
    assert stats.input_tokens > 0
    assert stats.output_tokens > 0
    assert stats.attempts_to_valid_json >= 1


def test_generate_hypotheses_deterministic_for_same_problem_id():
    client = MockLLMClient()
    problem = make_problem()
    chunks, sources_by_id = make_chunks_and_sources()

    hyps_1, _ = client.generate_hypotheses(problem, chunks, sources_by_id, top_k=5)
    hyps_2, _ = client.generate_hypotheses(problem, chunks, sources_by_id, top_k=5)

    assert [h.mechanism for h in hyps_1] == [h.mechanism for h in hyps_2]


def test_generate_hypotheses_without_chunks_still_produces_output():
    client = MockLLMClient()
    problem = make_problem()

    hypotheses, _ = client.generate_hypotheses(problem, [], {}, top_k=4)

    assert len(hypotheses) >= 3
    for h in hypotheses:
        assert h.cited_source_ids == []
        assert "базе знаний" in h.justification or "литератур" in h.justification


def test_extract_entities_finds_known_keywords():
    client = MockLLMClient()
    chunks, sources_by_id = make_chunks_and_sources()

    entities = client.extract_entities(chunks, sources_by_id)

    assert len(entities) > 0
    assert all(e.source_ids for e in entities)
