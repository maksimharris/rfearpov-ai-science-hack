from uuid import uuid4

from models.schemas import Chunk, Direction, GenerationRequest, Source, SourceType, TargetProblem
from src.llm.client import MockLLMClient


def make_problem(raw_text: str = "Нужно повысить жаропрочность лопаток турбины", **kwargs) -> TargetProblem:
    defaults = dict(
        target_property="жаропрочность",
        target_object="жаропрочный сплав",
        direction=Direction.increase,
    )
    defaults.update(kwargs)
    return TargetProblem(raw_text=raw_text, **defaults)


def make_chunks_and_sources() -> tuple[list[Chunk], dict]:
    source = Source(
        title="Тестовый источник",
        source_type=SourceType.article,
        language="ru",
        trust_weight=0.8,
    )
    chunks = [
        Chunk(source_id=source.id, text="Ниобий образует дисперсные карбонитриды в стали.", chunk_index=0),
        Chunk(source_id=source.id, text="Термообработка сплава влияет на структуру.", chunk_index=1),
    ]
    return chunks, {source.id: source}


def test_generate_hypotheses_returns_valid_schema_objects():
    client = MockLLMClient()
    problem = make_problem()
    chunks, sources_by_id = make_chunks_and_sources()
    request = GenerationRequest(problem=problem, top_k_hypotheses=5)

    response, stats = client.generate_hypotheses(request, chunks, sources_by_id)

    assert response.sufficient_sources is True
    assert 3 <= len(response.hypotheses) <= 5
    assert response.domain_description
    assert response.assumptions_and_context
    for h in response.hypotheses:
        assert h.problem_id == problem.id
        assert h.hypothesis_type == "evidence_based"
        assert h.cited_source_ids, "evidence_based гипотеза обязана ссылаться на источник (требование 8)"
        assert h.text and h.mechanism and h.justification
        assert 2 <= len(h.verification_plan) <= 4
        for step in h.verification_plan:
            assert step.description and step.success_criteria and step.failure_criteria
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
    request = GenerationRequest(problem=problem, top_k_hypotheses=5)

    resp_1, _ = client.generate_hypotheses(request, chunks, sources_by_id)
    resp_2, _ = client.generate_hypotheses(request, chunks, sources_by_id)

    assert [h.mechanism for h in resp_1.hypotheses] == [h.mechanism for h in resp_2.hypotheses]


def test_insufficient_sources_without_speculative_returns_empty_hypotheses():
    client = MockLLMClient()
    problem = make_problem()
    request = GenerationRequest(problem=problem, top_k_hypotheses=4, allow_speculative=False)

    response, _ = client.generate_hypotheses(request, [], {})

    assert response.sufficient_sources is False
    assert response.hypotheses == []
    assert response.warnings


def test_speculative_branch_generates_hypotheses_without_cited_sources():
    client = MockLLMClient()
    problem = make_problem()
    request = GenerationRequest(problem=problem, top_k_hypotheses=3, allow_speculative=True)

    response, _ = client.generate_hypotheses(request, [], {})

    assert response.sufficient_sources is False
    assert len(response.hypotheses) >= 3
    for h in response.hypotheses:
        assert h.hypothesis_type == "speculative"
        assert h.cited_source_ids == []
        assert h.justification.startswith("Гипотеза сформирована без достаточной опоры")


def test_response_language_matches_problem_language():
    client = MockLLMClient()
    chunks, sources_by_id = make_chunks_and_sources()

    problem_en = make_problem(
        raw_text="We need to increase the corrosion resistance of carbon steel pipeline by 20 percent",
        target_property="corrosion resistance",
        target_object="carbon steel pipeline",
    )
    request_en = GenerationRequest(problem=problem_en, top_k_hypotheses=3)
    response_en, _ = client.generate_hypotheses(request_en, chunks, sources_by_id)
    assert "Analyzed" in response_en.domain_description

    problem_zh = make_problem(
        raw_text="需要将中碳钢的淬透性提高百分之十五",
        target_property="淬透性",
        target_object="中碳钢",
    )
    request_zh = GenerationRequest(problem=problem_zh, top_k_hypotheses=3)
    response_zh, _ = client.generate_hypotheses(request_zh, chunks, sources_by_id)
    assert "已分析文献" in response_zh.domain_description


def test_metallurgy_problem_prefers_metallurgy_archetypes():
    client = MockLLMClient()
    chunks, sources_by_id = make_chunks_and_sources()
    problem = make_problem(
        raw_text="Нужно повысить жаропрочность никелевого сплава без изменения содержания рения",
        target_property="жаропрочность",
        target_object="никелевый сплав",
    )
    request = GenerationRequest(problem=problem, top_k_hypotheses=6)

    response, _ = client.generate_hypotheses(request, chunks, sources_by_id)

    chemistry_markers = ["катализатор", "ингибитор", "реагент"]
    for h in response.hypotheses:
        assert not any(marker in h.text.lower() for marker in chemistry_markers), h.text
