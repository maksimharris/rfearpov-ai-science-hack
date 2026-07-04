from uuid import uuid4

from src.ingestion.chunking import chunk_text


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("", source_id=uuid4()) == []


def test_chunk_text_short_text_single_chunk():
    source_id = uuid4()
    text = "слово " * 50  # меньше chunk_size_words по умолчанию (220)
    chunks = chunk_text(text, source_id=source_id)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].source_id == source_id


def test_chunk_text_produces_overlap():
    source_id = uuid4()
    words = [f"w{i}" for i in range(500)]
    text = " ".join(words)
    chunks = chunk_text(text, source_id=source_id, chunk_size_words=100, overlap_words=20)

    assert len(chunks) > 1
    # индексы идут по порядку начиная с 0
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # соседние чанки должны пересекаться: последние слова первого чанка
    # встречаются в начале второго
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    overlap = set(first_words[-20:]) & set(second_words[:20])
    assert overlap, "ожидалось пересечение слов между соседними чанками"


def test_chunk_text_invalid_overlap_raises():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("текст текст текст", source_id=uuid4(), chunk_size_words=10, overlap_words=10)
