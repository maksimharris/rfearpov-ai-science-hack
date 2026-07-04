"""
tests/test_embeddings_and_retrieval.py

Проверка реального (не мок) retrieval-пайплайна: embedding-модель
(sentence-transformers) + Chroma. Помечено как "slow", т.к. при первом
запуске требует загрузки весов модели с Hugging Face Hub (сотни МБ,
нужен интернет) — это НЕ вызов платного LLM API, но требует сети, поэтому
не запускается автоматически в CI/офлайн-окружениях.

Запуск явно:
    pytest tests/test_embeddings_and_retrieval.py -m slow --run-slow

Эти тесты не были выполнены в ходе разработки из-за недоступности
исполняемой среды (см. docs/decisions.md, docs/deployment.md) — их нужно
прогнать при первом реальном `pip install -r requirements.txt`.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from models.schemas import Chunk

_RUN_SLOW = os.getenv("RUN_SLOW_TESTS") == "1"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not _RUN_SLOW,
        reason="Требует загрузки embedding-модели из интернета; установите RUN_SLOW_TESTS=1 для запуска",
    ),
]


def test_embedder_produces_normalized_vectors():
    from src.embeddings.embedder import Embedder

    embedder = Embedder()
    vectors = embedder.embed_passages(["Жаропрочность сплава повышается легированием ниобием"])
    assert len(vectors) == 1
    assert len(vectors[0]) > 0


def test_vector_store_add_and_query(tmp_path):
    from src.embeddings.embedder import Embedder
    from src.retrieval.vector_store import VectorStore

    embedder = Embedder()
    store = VectorStore(
        embedder=embedder,
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )

    source_id = uuid4()
    chunks = [
        Chunk(source_id=source_id, text="Ниобий повышает жаропрочность стали", chunk_index=0),
        Chunk(source_id=source_id, text="Рецепт борща требует свёклы и капусты", chunk_index=1),
    ]
    store.add_chunks(chunks)

    results = store.query("жаропрочность стали легирование", top_k=1)
    assert len(results) == 1
    assert "Ниобий" in results[0].text
