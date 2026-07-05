"""
scripts/export_metrics.py

CLI для экспорта data/metrics_log.csv в реальный файл
metrics_hypothesis_factory.xlsx (раздел 5 ТЗ v2).

ТЗ v2: файл metrics_hypothesis_factory.xlsx с настоящими заголовками листа
«Лог запросов» и формулами листа «Дашборд» стал доступен в каталоге
проекта. Заголовки ниже сверены с ним один в один (строка 3 листа «Лог
запросов», столбцы A-S). Экспорт делает КОПИЮ шаблона и дописывает строки
лога начиная со строки 7 (строки 4-6 — примеры-образцы из оригинального
файла, их не трогаем) — так формулы листа «Дашборд» (диапазон до строки
504) продолжают работать при открытии файла в Excel/LibreOffice.

Столбцы H (Стоимость запроса) и J (Успех с 1-й попытки) в оригинальном
шаблоне — формулы, которые предполагают, что "Модель" всегда Lite/Pro. Наша
система умеет считать cost_rub и success_on_first_attempt сама (в т.ч. для
категории "Mock", которой в оригинальной формуле нет), поэтому для строк,
которые мы дописываем, эти два столбца перезаписываются нашими уже
посчитанными значениями (см. docs/decisions.md), а не оставляются как
формулы.

Столбцы is_speculative/sufficient_sources/problem_id/is_mock — расширения
сверх оригинального шаблона (ТЗ v2, раздел 3f/5), дописываются в столбцы
T-W с собственными подписями, чтобы не сдвигать оригинальные A-S и не
ломать формулы «Дашборда», которые ссылаются на диапазоны A:S.

Запуск:
    python -m scripts.export_metrics
    python -m scripts.export_metrics --input data/metrics_log.csv --output data/metrics_export.xlsx
"""

from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import openpyxl

from src.config import settings

SHEET_NAME = "Лог запросов"
FIRST_DATA_ROW = 7  # строки 4-6 в оригинале — примеры-образцы, не перезаписываем

# Порядок и заголовки — дословно строка 3 листа "Лог запросов" реального
# metrics_hypothesis_factory.xlsx (столбцы A-S).
MAIN_COLUMNS: list[tuple[str, str]] = [
    ("date", "Дата"),
    ("request_id", "ID запроса"),
    ("model", "Модель (Lite/Pro)"),
    ("input_tokens", "Входные токены"),
    ("output_tokens", "Выходные токены"),
    ("cached_tokens", "Кэшированные токены"),
    ("tool_tokens", "Токены инструментов"),
    ("cost_rub", "Стоимость запроса, руб"),
    ("attempts_to_valid_json", "Попыток до валидного JSON"),
    ("success_on_first_attempt", "Успех с 1-й попытки"),
    ("hypotheses_generated", "Гипотез сгенерировано"),
    ("hypotheses_with_justification", "Гипотез с корректным обоснованием"),
    ("hypotheses_passed_sanity_check", "Гипотез, прошедших смысловую проверку"),
    ("hypotheses_sent_for_verification", "Гипотез отправлено на верификацию"),
    ("confirmed_count", "Гипотез confirmed"),
    ("rejected_count", "Гипотез rejected"),
    ("generation_time_sec", "Время генерации, сек"),
    ("expert_manual_analysis_hours", "Время анализа экспертом вручную, ч"),
    ("expert_comment", "Комментарий эксперта"),
]

# Расширения сверх оригинального шаблона (ТЗ v2, раздел 3f/5) — дописываются
# после столбца S (19-й), см. docs/decisions.md.
EXTENSION_COLUMNS: list[tuple[str, str]] = [
    ("problem_id", "ID проблемы (расширение)"),
    ("is_speculative", "Спекулятивная гипотеза (расширение)"),
    ("sufficient_sources", "Источников достаточно (расширение)"),
    ("is_mock", "Мок-вызов (расширение)"),
]

ALL_COLUMNS = MAIN_COLUMNS + EXTENSION_COLUMNS

_INT_FIELDS = {
    "input_tokens", "output_tokens", "cached_tokens", "tool_tokens",
    "attempts_to_valid_json", "hypotheses_generated", "hypotheses_with_justification",
    "hypotheses_passed_sanity_check", "hypotheses_sent_for_verification",
    "confirmed_count", "rejected_count",
}
_FLOAT_FIELDS = {"cost_rub", "generation_time_sec", "expert_manual_analysis_hours"}
_BOOL_FIELDS = {"success_on_first_attempt", "is_speculative", "sufficient_sources", "is_mock"}
_DATE_FIELDS = {"date"}


def _cast_cell_value(field_name: str, raw: str):
    """CSV хранит всё как текст — приводим к реальным типам Excel-ячейки,
    иначе формулы SUM/AVERAGE на листе «Дашборд» будут игнорировать текстовые
    "числа" (частая скрытая причина неверных агрегатов в Excel)."""
    if raw is None or raw == "":
        return None
    if field_name in _INT_FIELDS:
        try:
            return int(float(raw))
        except ValueError:
            return raw
    if field_name in _FLOAT_FIELDS:
        try:
            return float(raw)
        except ValueError:
            return raw
    if field_name in _BOOL_FIELDS:
        return str(raw).strip().lower() in ("1", "true", "yes")
    if field_name in _DATE_FIELDS:
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return raw
    return raw


def _read_csv_rows(input_path: str) -> list[dict[str, str]]:
    with open(input_path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def export(input_path: str, output_path: str, template_path: str | None = None) -> Path:
    template = Path(template_path or settings.metrics_template_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_rows(input_path)

    if template.exists():
        shutil.copyfile(template, out)
        wb = openpyxl.load_workbook(out)
        ws = wb[SHEET_NAME]

        # Заголовки расширений (T-W) — в оригинале их нет, дописываем один раз.
        header_row = 3
        start_ext_col = len(MAIN_COLUMNS) + 1
        for offset, (_, header) in enumerate(EXTENSION_COLUMNS):
            ws.cell(row=header_row, column=start_ext_col + offset, value=header)

        for i, row in enumerate(rows):
            excel_row = FIRST_DATA_ROW + i
            for col_idx, (field_name, _) in enumerate(ALL_COLUMNS, start=1):
                value = _cast_cell_value(field_name, row.get(field_name, ""))
                ws.cell(row=excel_row, column=col_idx, value=value)

        wb.save(out)
    else:
        # Резервный вариант, если шаблон не найден рядом с проектом: обычный
        # xlsx только с данными лога (без листов "Дашборд"/"Тарифы").
        import pandas as pd

        header_map = dict(ALL_COLUMNS)
        ordered_cols = [c for c in header_map if rows and c in rows[0]]
        casted_rows = [
            {c: _cast_cell_value(c, r.get(c, "")) for c in ordered_cols} for r in rows
        ]
        df = pd.DataFrame(casted_rows).rename(columns=header_map)
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=SHEET_NAME, index=False)
        print(
            f"ВНИМАНИЕ: шаблон {template} не найден — создан файл только с "
            "данными лога, без листов «Дашборд»/«Тарифы и допущения»."
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=settings.metrics_log_path)
    parser.add_argument(
        "--output",
        default=str(Path(settings.data_dir) / "metrics_export.xlsx"),
    )
    parser.add_argument("--template", default=settings.metrics_template_path)
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Лог метрик не найден: {args.input} (ещё не было ни одного вызова генерации?)")
        return

    out_path = export(args.input, args.output, args.template)
    print(f"Экспортировано: {out_path}")


if __name__ == "__main__":
    main()
