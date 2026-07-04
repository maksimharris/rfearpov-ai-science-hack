"""
src/api/dependencies.py

FastAPI dependency-провайдеры для тяжёлых/синглтон-объектов: хранилище
SQLite, векторная БД (embedding-модель грузится один раз), LLM-клиент
(выбирается фабрикой по LLM_PROVIDER — раздел 4 ТЗ).
"""

from __future__ import annotations

from functools import lru_cache

from src.embeddings.embedder import get_embedder
from src.llm.client import LLMClient
from src.llm.factory import get_llm_client as _resolve_llm_client
from src.retrieval.vector_store import VectorStore
from src.storage.db import Storage, get_storage


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    # get_embedder() сам по себе @lru_cache — модель грузится в память один
    # раз на процесс (это может занять десятки секунд при первом запуске:
    # загрузка весов sentence-transformers с Hugging Face Hub).
    return VectorStore(embedder=get_embedder())


def storage_dependency() -> Storage:
    return get_storage()


def vector_store_dependency() -> VectorStore:
    return get_vector_store()


def llm_client_dependency() -> LLMClient:
    return _resolve_llm_client()
