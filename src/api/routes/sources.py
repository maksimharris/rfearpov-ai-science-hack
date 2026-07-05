"""
src/api/routes/sources.py

Приём и парсинг документов базы знаний, чанкинг, эмбеддинг и загрузка в
Chroma (раздел 2 ТЗ: "приём и парсинг документов, чанкинг, эмбеддинги —
этот компонент не требует платного LLM API и должен работать по-настоящему").
"""

from __future__ import annotations

import shutil
from datetime import date as date_type
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from models.schemas import Source, SourceType
from src.api.dependencies import storage_dependency, vector_store_dependency
from src.config import settings
from src.ingestion.chunking import chunk_text
from src.ingestion.loaders import UnsupportedFileTypeError, load_document, supported_extensions
from src.ingestion.parsers import detect_language
from src.retrieval.vector_store import VectorStore
from src.storage.db import Storage

router = APIRouter(tags=["sources"])


@router.post("/sources/upload", response_model=Source)
def upload_source(
    file: UploadFile = File(...),
    title: str = Form(...),
    source_type: SourceType = Form(...),
    authors: str = Form(""),
    date: str | None = Form(None),
    language: str = Form(
        "",
        description=(
            "Код языка (ru/en/zh). Если оставить пустым — определяется "
            "автоматически по тексту документа (ТЗ v2, раздел 3b)."
        ),
    ),
    storage: Storage = Depends(storage_dependency),
    vector_store: VectorStore = Depends(vector_store_dependency),
) -> Source:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in supported_extensions():
        raise HTTPException(
            status_code=400,
            detail=f"Формат {suffix!r} не поддерживается. Поддерживаются: {supported_extensions()}",
        )

    raw_dir = Path(settings.raw_docs_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest_path = raw_dir / f"{uuid4()}_{Path(file.filename).name}"
    with dest_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        text = load_document(dest_path)
    except UnsupportedFileTypeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001 - хотим отдать читаемую ошибку парсинга клиенту
        raise HTTPException(status_code=422, detail=f"Не удалось разобрать файл: {e}") from e

    parsed_date: date_type | None = None
    if date:
        try:
            parsed_date = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(status_code=400, detail="date должен быть в формате YYYY-MM-DD")

    detected_language = language.strip() or detect_language(text)

    source = Source(
        title=title,
        authors=[a.strip() for a in authors.split(",") if a.strip()],
        date=parsed_date,
        source_type=source_type,
        language=detected_language,
        file_path=str(dest_path),
    )

    chunks = chunk_text(text, source_id=source.id)
    if not chunks:
        raise HTTPException(status_code=422, detail="Файл не содержит извлекаемого текста")

    vector_store.add_chunks(chunks)
    storage.save_source(source)

    return source


@router.get("/sources", response_model=list[Source])
def list_sources(storage: Storage = Depends(storage_dependency)) -> list[Source]:
    return storage.list_sources()
