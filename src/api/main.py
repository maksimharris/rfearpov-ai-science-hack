"""
src/api/main.py

Точка входа FastAPI-приложения (запускается через
`uvicorn src.api.main:app`, см. docker-compose.yml).
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import feedback, generation, health, metrics, sources
from src.config import settings

app = FastAPI(
    title="Фабрика гипотез — API",
    description=(
        "Прототип backend'а системы генерации и ранжирования гипотез. "
        "LLM_PROVIDER=mock по умолчанию — реальные вызовы LLM API не "
        "выполняются (см. README.md → 'Как подключить реальный LLM')."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(generation.router)
app.include_router(sources.router)
app.include_router(feedback.router)
app.include_router(metrics.router)


@app.on_event("startup")
def on_startup() -> None:
    settings.ensure_data_dirs()
