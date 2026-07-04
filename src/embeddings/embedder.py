"""
src/embeddings/embedder.py

Реальная (не мок) локальная эмбеддинг-модель на базе sentence-transformers.
Не требует ключей и внешнего API (кроме одноразовой загрузки весов модели
с Hugging Face Hub при первом запуске — это не платный LLM-вызов, а
разовая загрузка файлов модели, что разрешено разделом 3 ТЗ).

Модель по умолчанию: intfloat/multilingual-e5-small (см. env.example) —
мультиязычная (в т.ч. русский), достаточно компактная для CPU-инференса
в докер-контейнере без GPU.

ВАЖНО: модели семейства E5 обучены с префиксами "query: " и "passage: "
для запросов и документов соответственно — без этого качество retrieval
заметно хуже. embed_query/embed_passages учитывают это автоматически.
"""

from __future__ import annotations

from functools import lru_cache

from src.config import settings


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        # Импорт внутри __init__, а не на верхнем уровне модуля: тяжёлая
        # зависимость (torch) не должна блокировать импорт модулей, которые
        # Embedder не используют (например, юнит-тесты ranking/feedback).
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model_name
        self._model = SentenceTransformer(self.model_name)
        self._is_e5_family = "e5" in self.model_name.lower()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts] if self._is_e5_family else texts
        vectors = self._model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        prefixed = f"query: {text}" if self._is_e5_family else text
        vector = self._model.encode([prefixed], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"query: {t}" for t in texts] if self._is_e5_family else texts
        vectors = self._model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton: модель грузится в память один раз на процесс (загрузка
    занимает заметное время и память — не хотим повторять её на каждый
    запрос)."""
    return Embedder()
