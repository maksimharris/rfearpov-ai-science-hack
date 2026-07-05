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


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    # ТЗ v2 + явное решение пользователя: по умолчанию система работает с
    # реальным LLM (Yandex AI Studio), не с моком. LLM_PROVIDER=mock
    # остаётся доступен и полностью поддерживается - используется в
    # автотестах (pytest) и как ручной fallback, если ключ Yandex временно
    # недоступен, но НЕ является дефолтным поведением приложения.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "yandex"))
    llm_model_name: str = field(default_factory=lambda: _env("LLM_MODEL_NAME", "mock-materials-hypothesis-v1"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))

    # --- Yandex AI Studio (ТЗ v2, раздел 4) ---
    yandex_cloud_api_key: str = field(default_factory=lambda: _env("YANDEX_CLOUD_API_KEY", ""))
    yandex_cloud_folder: str = field(default_factory=lambda: _env("YANDEX_CLOUD_FOLDER", ""))
    yandex_cloud_model: str = field(
        default_factory=lambda: _env("YANDEX_CLOUD_MODEL", "qwen3-235b-a22b-fp8/latest")
    )
    yandex_base_url: str = field(
        default_factory=lambda: _env("YANDEX_BASE_URL", "https://ai.api.cloud.yandex.net/v1")
    )
    # ТЗ v2, раздел 4.1: max_output_tokens = base + per_hypothesis * top_k_hypotheses,
    # а не фиксированное маленькое число (иначе структурированный JSON-ответ обрежется).
    yandex_max_output_tokens_base: int = field(
        default_factory=lambda: _env_int("YANDEX_MAX_OUTPUT_TOKENS_BASE", 600)
    )
    yandex_max_output_tokens_per_hypothesis: int = field(
        default_factory=lambda: _env_int("YANDEX_MAX_OUTPUT_TOKENS_PER_HYPOTHESIS", 700)
    )
    yandex_temperature: float = field(default_factory=lambda: _env_float("YANDEX_TEMPERATURE", 0.35))
    yandex_top_p: float = field(default_factory=lambda: _env_float("YANDEX_TOP_P", 0.8))
    yandex_max_retries: int = field(default_factory=lambda: _env_int("YANDEX_MAX_RETRIES", 2))

    # --- Тарифы Yandex AI Studio (лист «Тарифы и допущения» metrics_hypothesis_factory.xlsx) ---
    # Используются для оценки cost_rub мок-вызовов и как запасной вариант для
    # реальных вызовов, если ответ API не содержит стоимость напрямую.
    price_lite_rub_per_1k_tokens: float = field(
        default_factory=lambda: _env_float("PRICE_LITE_RUB_PER_1K_TOKENS", 0.2)
    )
    price_pro_rub_per_1k_tokens: float = field(
        default_factory=lambda: _env_float("PRICE_PRO_RUB_PER_1K_TOKENS", 0.6)
    )
    cache_token_discount_factor: float = field(
        default_factory=lambda: _env_float("CACHE_TOKEN_DISCOUNT_FACTOR", 4.0)
    )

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
    # ТЗ v2, раздел 3f: порог достаточности источников. relevance_score = 1 - cosine_distance
    # (эвристика, см. docs/decisions.md) — чанк считается релевантным, если score >= MIN_RELEVANCE_SCORE.
    min_relevance_score: float = field(default_factory=lambda: _env_float("MIN_RELEVANCE_SCORE", 0.55))
    min_relevant_chunks: int = field(default_factory=lambda: _env_int("MIN_RELEVANT_CHUNKS", 2))

    # --- Feedback / retraining (ТЗ v2, раздел 3c) ---
    trust_weight_step_confirm: float = field(
        default_factory=lambda: _env_float("TRUST_WEIGHT_STEP_CONFIRM", 0.05)
    )
    trust_weight_step_reject: float = field(
        default_factory=lambda: _env_float("TRUST_WEIGHT_STEP_REJECT", -0.03)
    )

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
    # ТЗ v2: реальный шаблон метрик стал доступен в каталоге проекта.
    # scripts/export_metrics.py пишет строки лога в копию этого файла начиная
    # со строки 7 листа «Лог запросов», сохраняя инструкции/примеры/формулы
    # листа «Дашборд».
    metrics_template_path: str = field(
        default_factory=lambda: _env(
            "METRICS_TEMPLATE_PATH", "./metrics_hypothesis_factory.xlsx"
        )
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
