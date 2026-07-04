"""
src/ingestion/chunking.py

Разбиение "сырого" текста источника на чанки (models.schemas.Chunk) для
последующего эмбеддинга и загрузки в векторную БД. Чанкинг по словам со
скользящим окном и перекрытием — простой и предсказуемый подход, достаточный
для прототипа; не требует LLM и не делает сетевых вызовов.
"""

from __future__ import annotations

from uuid import UUID

from models.schemas import Chunk

DEFAULT_CHUNK_SIZE_WORDS = 220
DEFAULT_OVERLAP_WORDS = 40


def chunk_text(
    text: str,
    source_id: UUID,
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Разбивает text на пересекающиеся чанки по chunk_size_words слов
    с overlap_words слов перекрытия между соседними чанками."""
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words должен быть меньше chunk_size_words")

    words = text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    step = chunk_size_words - overlap_words
    idx = 0
    chunk_index = 0
    while idx < len(words):
        window = words[idx : idx + chunk_size_words]
        chunk_str = " ".join(window).strip()
        if chunk_str:
            chunks.append(
                Chunk(
                    source_id=source_id,
                    text=chunk_str,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
        if idx + chunk_size_words >= len(words):
            break
        idx += step
    return chunks
