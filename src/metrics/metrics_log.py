"""
src/metrics/metrics_log.py

Логирование метрик каждого вызова генерации в CSV-файл (data/metrics_log.csv
по умолчанию, см. src/config.py: METRICS_LOG_PATH), эквивалентный по полям
листу «Лог запросов» файла metrics_hypothesis_factory.xlsx (раздел 5 ТЗ для
Claude Code).

ВАЖНО (см. также docs/decisions.md): файл metrics_hypothesis_factory.xlsx
отсутствовал в каталоге проекта на момент разработки, поэтому точные
названия столбцов листа «Лог запросов» не подтверждены — здесь
используются английские snake_case-имена полей MetricsLogEntry
(models/schemas.py), а сопоставление с русскими заголовками для вставки в
Excel сделано в scripts/export_metrics.py. Когда файл станет доступен,
нужно свести заголовки один в один (это НЕ требует пересчёта данных —
только переименование столбцов при экспорте).
"""

from __future__ import annotations

import csv
from pathlib import Path
from uuid import UUID

from models.schemas import FeedbackStatus, MetricsLogEntry
from src.config import settings
from src.storage.db import Storage

CSV_COLUMNS = list(MetricsLogEntry.model_fields.keys())


def _entry_to_row(entry: MetricsLogEntry) -> dict[str, str]:
    dumped = entry.model_dump(mode="json")
    return {col: ("" if dumped[col] is None else str(dumped[col])) for col in CSV_COLUMNS}


def _log_path(path: str | None = None) -> Path:
    p = Path(path or settings.metrics_log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def append_entry(entry: MetricsLogEntry, path: str | None = None) -> None:
    """Добавляет одну строку в CSV-лог. Создаёт файл с заголовком, если его
    ещё нет."""
    log_path = _log_path(path)
    file_exists = log_path.exists() and log_path.stat().st_size > 0

    with log_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(_entry_to_row(entry))


def read_all_rows(path: str | None = None) -> list[dict[str, str]]:
    log_path = _log_path(path)
    if not log_path.exists():
        return []
    with log_path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_all_rows(rows: list[dict[str, str]], path: str | None = None) -> None:
    log_path = _log_path(path)
    with log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def recompute_feedback_counts(
    request_id: UUID,
    storage: Storage,
    path: str | None = None,
) -> None:
    """Пересчитывает confirmed_count/rejected_count/expert_comment для
    строки лога с данным request_id по текущему состоянию гипотез в
    хранилище. Вызывается из feedback-роута API после записи фидбэка, чтобы
    лог метрик оставался согласован с реальными confirmed/rejected без
    дополнительной ручной разметки (см. цель раздела 5 ТЗ)."""
    hypotheses = storage.get_hypotheses_by_request(request_id)
    confirmed = sum(1 for h in hypotheses if h.feedback_status == FeedbackStatus.confirmed)
    rejected = sum(1 for h in hypotheses if h.feedback_status == FeedbackStatus.rejected)
    last_comment = next(
        (h.expert_comment for h in reversed(hypotheses) if h.expert_comment), None
    )

    rows = read_all_rows(path)
    updated = False
    for row in rows:
        if row.get("request_id") == str(request_id):
            row["confirmed_count"] = str(confirmed)
            row["rejected_count"] = str(rejected)
            if last_comment:
                row["expert_comment"] = last_comment
            updated = True
            break

    if updated:
        _write_all_rows(rows, path)
