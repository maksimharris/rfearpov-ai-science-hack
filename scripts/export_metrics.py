"""
scripts/export_metrics.py

CLI для экспорта data/metrics_log.csv в формат, готовый для вставки в лист
«Лог запросов» файла metrics_hypothesis_factory.xlsx (раздел 5 ТЗ для
Claude Code, пункт 2).

Запуск:
    python -m scripts.export_metrics
    python -m scripts.export_metrics --input data/metrics_log.csv --output data/metrics_export.xlsx

ВАЖНО: файл metrics_hypothesis_factory.xlsx отсутствовал в каталоге проекта
на момент разработки, поэтому порядок и русские названия столбцов ниже —
лучшее приближение по тексту раздела 5 ТЗ, а не сверенные один-в-один с
оригиналом названия. Как только оригинальный xlsx станет доступен — нужно
свести COLUMN_MAP ниже с реальными заголовками листа «Лог запросов»
(это переименование колонок, данные пересчитывать не нужно). См.
docs/decisions.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import settings

# Порядок и русские заголовки соответствуют перечислению полей в разделе 5
# ТЗ для Claude Code, один в один по тексту документа.
COLUMN_MAP: dict[str, str] = {
    "date": "Дата",
    "request_id": "ID запроса",
    "model": "Модель",
    "input_tokens": "Входные токены",
    "output_tokens": "Выходные токены",
    "cached_tokens": "Кэшированные токены",
    "tool_tokens": "Инструментальные токены",
    "cost_usd": "Стоимость запроса (USD)",
    "attempts_to_valid_json": "Число попыток до валидного JSON",
    "success_on_first_attempt": "Успех с первой попытки",
    "hypotheses_generated": "Число сгенерированных гипотез",
    "hypotheses_with_justification": "Число гипотез с обоснованием",
    "hypotheses_passed_sanity_check": "Число гипотез, прошедших смысловую проверку",
    "hypotheses_sent_for_verification": "Число гипотез, отправленных на верификацию",
    "confirmed_count": "Confirmed",
    "rejected_count": "Rejected",
    "generation_time_sec": "Время генерации (сек)",
    "expert_comment": "Комментарий эксперта",
    # Дополнительные поля сверх дословного перечня раздела 5 — полезны для
    # анализа, но не входили в исходный список; вынесены в конец, чтобы не
    # ломать порядок основных столбцов при вставке в существующий лист.
    "problem_id": "ID проблемы (доп.)",
    "is_mock": "is_mock (доп.)",
}


def export(input_path: str, output_path: str, sheet_name: str = "Лог запросов") -> Path:
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    # сохраняем только известные колонки в нужном порядке (на случай, если
    # в CSV со временем добавятся новые технические поля)
    ordered_cols = [c for c in COLUMN_MAP if c in df.columns]
    df = df[ordered_cols].rename(columns=COLUMN_MAP)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=settings.metrics_log_path)
    parser.add_argument(
        "--output",
        default=str(Path(settings.data_dir) / "metrics_export.xlsx"),
    )
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Лог метрик не найден: {args.input} (ещё не было ни одного вызова генерации?)")
        return

    out_path = export(args.input, args.output)
    print(f"Экспортировано: {out_path}")


if __name__ == "__main__":
    main()
