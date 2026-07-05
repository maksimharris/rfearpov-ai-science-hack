"""
tests/test_export_metrics.py

Проверяет scripts/export_metrics.py против РЕАЛЬНОГО файла
metrics_hypothesis_factory.xlsx (ТЗ v2, раздел 5): заголовки совпадают
один в один, строки-примеры (4-6) не затираются, данные пишутся с 7-й
строки, числовые/булевы поля приходят в Excel правильным типом (не текстом
— иначе SUM/AVERAGE на листе «Дашборд» их проигнорируют).
"""

from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

import openpyxl
import pytest

from models.schemas import MetricsLogEntry
from scripts.export_metrics import FIRST_DATA_ROW, MAIN_COLUMNS, SHEET_NAME, export
from src.config import settings
from src.metrics import metrics_log

TEMPLATE_PATH = Path(settings.metrics_template_path)


@pytest.mark.skipif(not TEMPLATE_PATH.exists(), reason="metrics_hypothesis_factory.xlsx недоступен")
def test_export_writes_real_headers_and_preserves_examples(tmp_path):
    csv_path = tmp_path / "metrics_log.csv"
    entry = MetricsLogEntry(
        problem_id=uuid4(),
        model="Pro",
        input_tokens=500,
        output_tokens=800,
        cached_tokens=100,
        tool_tokens=0,
        cost_rub=0.75,
        attempts_to_valid_json=1,
        success_on_first_attempt=True,
        hypotheses_generated=4,
        hypotheses_with_justification=4,
        hypotheses_passed_sanity_check=3,
        hypotheses_sent_for_verification=1,
        confirmed_count=1,
        rejected_count=0,
        generation_time_sec=12.5,
        expert_manual_analysis_hours=4.0,
        expert_comment=None,
        is_speculative=False,
        sufficient_sources=True,
        is_mock=False,
    )
    metrics_log.append_entry(entry, path=str(csv_path))

    out_path = tmp_path / "export.xlsx"
    export(str(csv_path), str(out_path), str(TEMPLATE_PATH))

    wb = openpyxl.load_workbook(out_path)
    ws = wb[SHEET_NAME]

    header_row = [ws.cell(row=3, column=i + 1).value for i in range(len(MAIN_COLUMNS))]
    assert header_row == [h for _, h in MAIN_COLUMNS]

    # Строки-примеры 4-6 должны остаться нетронутыми (не наши данные).
    example_request_id = ws.cell(row=4, column=2).value
    assert example_request_id == "REQ-0001"

    # Наша единственная строка лога попадает ровно в FIRST_DATA_ROW.
    row = [ws.cell(row=FIRST_DATA_ROW, column=i + 1).value for i in range(len(MAIN_COLUMNS))]
    field_names = [f for f, _ in MAIN_COLUMNS]
    row_dict = dict(zip(field_names, row))

    assert row_dict["model"] == "Pro"
    assert isinstance(row_dict["input_tokens"], int) and row_dict["input_tokens"] == 500
    assert isinstance(row_dict["cost_rub"], float) and row_dict["cost_rub"] == 0.75
    assert row_dict["success_on_first_attempt"] is True

    # Лист «Дашборд» и «Тарифы и допущения» из шаблона должны сохраниться.
    assert "Дашборд" in wb.sheetnames
    assert "Тарифы и допущения" in wb.sheetnames


@pytest.mark.skipif(not TEMPLATE_PATH.exists(), reason="metrics_hypothesis_factory.xlsx недоступен")
def test_export_multiple_rows_sequential(tmp_path):
    csv_path = tmp_path / "metrics_log.csv"
    for i in range(3):
        entry = MetricsLogEntry(
            problem_id=uuid4(),
            model="Mock",
            input_tokens=100 + i,
            output_tokens=200 + i,
            hypotheses_generated=2,
            is_mock=True,
        )
        metrics_log.append_entry(entry, path=str(csv_path))

    out_path = tmp_path / "export.xlsx"
    export(str(csv_path), str(out_path), str(TEMPLATE_PATH))

    wb = openpyxl.load_workbook(out_path)
    ws = wb[SHEET_NAME]
    for i in range(3):
        excel_row = FIRST_DATA_ROW + i
        assert ws.cell(row=excel_row, column=4).value == 100 + i  # Входные токены
