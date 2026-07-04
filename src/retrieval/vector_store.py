"""
src/retrieval/vector_store.py

Обёртка над Chroma в persistent-режиме (том данных переживает пересборку
контейнера — см. docker-compose.yml, volume ./data:/app/data).

Хранит только текст+метаданные+эмбеддинг чанка (для поиска). Полные
структурированные объекты Source/Chunk/Entity/Hypothesis живут в
src/storage/db.py (SQLite) — Chroma используется исключительно как
векторный индекс, а не как основная БД.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from models.schemas import Chunk
from src.config import settings
from src.embeddings.embedder import Embedder


@dataclass
class RetrievedChunk:
    chunk_id: UUID
    source_id: UUID
    chunk_index: int
    text: str
    distance: float


class VectorStore:
    def __init__(
        self,
        embedder: Embedder,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        import chromadb

        self.embedder = embedder
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_passages(texts)
        self._collection.upsert(
            ids=[str(c.id) for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {"source_id": str(c.source_id), "chunk_index": c.chunk_index} for c in chunks
            ],
        )

    def query(self, query_text: str, top_k: int) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed_query(query_text)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        retrieved: list[RetrievedChunk] = []
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=UUID(chunk_id),
                    source_id=UUID(meta["source_id"]),
                    chunk_index=meta["chunk_index"],
                    text=doc,
                    distance=dist,
                )
            )
        return retrieved

    def query_multi(self, query_texts: list[str], top_k_per_query: int) -> list[RetrievedChunk]:
        """Multi-query retrieval: выполняет отдельный поиск по каждому варианту
        запроса и объединяет результаты, убирая дубликаты по chunk_id
        (оставляя наименьшую дистанцию, если чанк найден несколькими
        запросами)."""
        best_by_chunk: dict[UUID, RetrievedChunk] = {}
        for q in query_texts:
            for rc in self.query(q, top_k_per_query):
                existing = best_by_chunk.get(rc.chunk_id)
                if existing is None or rc.distance < existing.distance:
                    best_by_chunk[rc.chunk_id] = rc
        return sorted(best_by_chunk.values(), key=lambda r: r.distance)

    def count(self) -> int:
        return self._collection.count()
