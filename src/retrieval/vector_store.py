"""
src/retrieval/vector_store.py

Обёртка над Chroma в persistent-режиме (том данных переживает пересборку
контейнера — см. docker-compose.yml, volume ./data:/app/data).

Хранит только текст+метаданные+эмбеддинг чанка (для поиска). Полные
структурированные объекты Source/Chunk/Entity/Hypothesis живут в
src/storage/db.py (SQLite) — Chroma используется исключительно как
векторный индекс, а не как основная БД.

ТЗ v2, раздел 3c, требование 4: скор релевантности учитывает trust_weight
источника как множитель — источники, чьи гипотезы эксперт систематически
отклоняет, реже попадают в топ-k при похожих запросах. Логика вынесена в
чистую функцию `apply_trust_weighting`, не зависящую от Chroma, чтобы её
можно было протестировать без реальной embedding-модели (см.
tests/test_trust_weighted_retrieval.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from models.schemas import Chunk
from src.config import settings
from src.embeddings.embedder import Embedder

# Берём с запасом больше кандидатов из Chroma, чем нужно в итоге — чтобы
# после переранжирования по trust_weight в топ-k всё ещё попадало top_k
# лучших (иначе can происходить, что "сырой" top_k по чистой дистанции уже
# отрезал более доверенный, но чуть менее близкий по косинусу чанк).
_CANDIDATE_POOL_MULTIPLIER = 3
_CANDIDATE_POOL_MIN_EXTRA = 5


@dataclass
class RetrievedChunk:
    chunk_id: UUID
    source_id: UUID
    chunk_index: int
    text: str
    distance: float
    relevance_score: float = 0.0


def relevance_from_distance(distance: float) -> float:
    """Косинусная дистанция Chroma -> "сырой" скор релевантности (без учёта
    trust_weight): 0 (дистанция 0, идеальное совпадение) даёт скор 1.0,
    дистанция >= 1 даёт скор <= 0. Эвристика, см. docs/decisions.md —
    порог MIN_RELEVANCE_SCORE калибровался приблизительно, не аналитически."""
    return max(0.0, 1.0 - distance)


def apply_trust_weighting(
    candidates: list[RetrievedChunk],
    trust_weights: dict[UUID, float] | None,
    top_k: int,
) -> list[RetrievedChunk]:
    """Пересчитывает relevance_score = relevance_from_distance(distance) *
    trust_weight(source_id) (по умолчанию 1.0, если источник неизвестен) и
    возвращает top_k кандидатов, отсортированных по убыванию relevance_score.
    Чистая функция — не обращается к Chroma/БД, поэтому легко тестируется."""
    trust_weights = trust_weights or {}
    scored = []
    for c in candidates:
        weight = trust_weights.get(c.source_id, 1.0)
        c.relevance_score = relevance_from_distance(c.distance) * weight
        scored.append(c)
    scored.sort(key=lambda r: r.relevance_score, reverse=True)
    return scored[:top_k]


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

    def _query_candidates(self, query_text: str, n_results: int) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed_query(query_text)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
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
                    relevance_score=relevance_from_distance(dist),
                )
            )
        return retrieved

    def query(
        self,
        query_text: str,
        top_k: int,
        trust_weights: dict[UUID, float] | None = None,
    ) -> list[RetrievedChunk]:
        pool_size = max(top_k * _CANDIDATE_POOL_MULTIPLIER, top_k + _CANDIDATE_POOL_MIN_EXTRA)
        candidates = self._query_candidates(query_text, pool_size)
        return apply_trust_weighting(candidates, trust_weights, top_k)

    def query_multi(
        self,
        query_texts: list[str],
        top_k_per_query: int,
        trust_weights: dict[UUID, float] | None = None,
    ) -> list[RetrievedChunk]:
        """Multi-query retrieval: выполняет отдельный поиск по каждому варианту
        запроса и объединяет результаты, убирая дубликаты по chunk_id
        (оставляя больший relevance_score, если чанк найден несколькими
        запросами), затем берёт top_k_per_query лучших по совокупности."""
        best_by_chunk: dict[UUID, RetrievedChunk] = {}
        pool_size = max(
            top_k_per_query * _CANDIDATE_POOL_MULTIPLIER, top_k_per_query + _CANDIDATE_POOL_MIN_EXTRA
        )
        for q in query_texts:
            candidates = self._query_candidates(q, pool_size)
            for rc in apply_trust_weighting(candidates, trust_weights, pool_size):
                existing = best_by_chunk.get(rc.chunk_id)
                if existing is None or rc.relevance_score > existing.relevance_score:
                    best_by_chunk[rc.chunk_id] = rc
        merged = sorted(best_by_chunk.values(), key=lambda r: r.relevance_score, reverse=True)
        return merged[:top_k_per_query]

    def count(self) -> int:
        return self._collection.count()
