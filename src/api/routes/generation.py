from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from models.schemas import GenerationRequest, GenerationResponse, Hypothesis, RerankRequest
from src.api.dependencies import llm_client_dependency, storage_dependency, vector_store_dependency
from src.llm.client import LLMClient
from src.rag_core.hypothesis_generator import generate
from src.ranking.ranker import rank_hypotheses
from src.retrieval.vector_store import VectorStore
from src.storage.db import Storage

router = APIRouter(tags=["generation"])


@router.post("/generate", response_model=GenerationResponse)
def generate_hypotheses(
    request: GenerationRequest,
    llm_client: LLMClient = Depends(llm_client_dependency),
    storage: Storage = Depends(storage_dependency),
    vector_store: VectorStore = Depends(vector_store_dependency),
) -> GenerationResponse:
    return generate(request, llm_client=llm_client, storage=storage, vector_store=vector_store)


@router.post("/rerank", response_model=list[Hypothesis])
def rerank_hypotheses(request: RerankRequest) -> list[Hypothesis]:
    """ТЗ v2, раздел 3a, требование 7: пересчитать final_rank_score и порядок
    гипотез по новым весам без обращения к LLM/retrieval - чистая функция
    над уже сгенерированными гипотезами, дешёвая и мгновенная, поэтому
    Streamlit может звать её на каждое изменение слайдера."""
    return rank_hypotheses(request.hypotheses, request.weights)


@router.get("/hypotheses/{problem_id}", response_model=list[Hypothesis])
def list_hypotheses(
    problem_id: UUID,
    storage: Storage = Depends(storage_dependency),
) -> list[Hypothesis]:
    hypotheses = storage.get_hypotheses_by_problem(problem_id)
    if not hypotheses:
        raise HTTPException(status_code=404, detail="Гипотезы для этой проблемы не найдены")
    return hypotheses
