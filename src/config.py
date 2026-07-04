"""
src/config.py

Единая точка чтения конфигурации из переменных окружения (.env).
Все модули должны брать настройки отсюда, а не читать os.environ напрямую
— это упрощает тестирование (можно подменить Settings) и документирует,
какие переменные вообще существуют (список должен соответствовать
env.example).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Загружаем .env, если он есть (в docker-compose переменные приходят через
# env_file, но при локальном запуске `python -m ...` без docker это нужно).
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "mock"))
    llm_model_name: str = field(default_factory=lambda: _env("LLM_MODEL_NAME", "mock-materials-hypothesis-v1"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    yandex_api_key: str = field(default_factory=lambda: _env("YANDEX_API_KEY", ""))

    # --- Embeddings ---
    embedding_model_name: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")
    )

    # --- Chroma ---
    chroma_persist_dir: str = field(
        default_factory=lambda: _env("CHROMA_PERSIST_DIR", "./data/knowledge_base.db")
    )
    chroma_collection_name: str = field(
        default_factory=lambda: _env("CHROMA_COLLECTION_NAME", "hypothesis_factory_kb")
    )

    # --- Retrieval ---
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 5))
    multi_query_count: int = field(default_factory=lambda: _env_int("MULTI_QUERY_COUNT", 3))

    # --- API ---
    api_host: str = field(default_factory=lambda: _env("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))

    # --- Frontend ---
    backend_url: str = field(default_factory=lambda: _env("BACKEND_URL", "http://localhost:8000"))

    # --- Хранилища данных (добавлено сверх исходного .env.example — нужны
    # пути для SQLite и CSV-лога метрик; см. docs/decisions.md) ---
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "./data"))
    sqlite_path: str = field(default_factory=lambda: _env("SQLITE_PATH", "./data/app_storage.db"))
    metrics_log_path: str = field(
        default_factory=lambda: _env("METRICS_LOG_PATH", "./data/metrics_log.csv")
    )
    raw_docs_dir: str = field(default_factory=lambda: _env("RAW_DOCS_DIR", "./data/raw"))

    # --- Прочее ---
    app_env: str = field(default_factory=lambda: _env("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    def ensure_data_dirs(self) -> None:
        for path in (self.data_dir, self.raw_docs_dir, Path(self.chroma_persist_dir).as_posix()):
            Path(path).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.metrics_log_path).parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
