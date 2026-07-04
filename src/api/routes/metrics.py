from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from scripts.export_metrics import export as export_metrics_to_xlsx
from src.config import settings
from src.metrics import metrics_log

router = APIRouter(tags=["metrics"])


@router.get("/metrics/log")
def get_metrics_log() -> list[dict]:
    """Сырые строки лога метрик в формате JSON (для отладки/дашбордов)."""
    return metrics_log.read_all_rows()


@router.get("/metrics/export")
def export_metrics() -> FileResponse:
    """Отдаёт data/metrics_log.csv, переформатированный под лист «Лог
    запросов» metrics_hypothesis_factory.xlsx, как .xlsx-файл (раздел 5
    ТЗ, пункт 2)."""
    if not Path(settings.metrics_log_path).exists():
        raise HTTPException(
            status_code=404,
            detail="Лог метрик пуст: ещё не было ни одного вызова /generate",
        )
    output_path = Path(settings.data_dir) / "metrics_export.xlsx"
    export_metrics_to_xlsx(settings.metrics_log_path, str(output_path))
    return FileResponse(
        path=output_path,
        filename="metrics_export.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
