from uuid import uuid4

from models.schemas import MetricsLogEntry
from src.metrics import metrics_log


def test_append_and_read_roundtrip(tmp_path):
    log_path = tmp_path / "metrics_log.csv"
    entry = MetricsLogEntry(
        problem_id=uuid4(),
        model="mock-materials-hypothesis-v1",
        input_tokens=100,
        output_tokens=200,
        hypotheses_generated=5,
        is_mock=True,
    )

    metrics_log.append_entry(entry, path=str(log_path))
    rows = metrics_log.read_all_rows(str(log_path))

    assert len(rows) == 1
    assert rows[0]["request_id"] == str(entry.request_id)
    assert rows[0]["model"] == "mock-materials-hypothesis-v1"
    assert rows[0]["hypotheses_generated"] == "5"
    assert rows[0]["is_mock"] == "True"


def test_append_multiple_rows_keeps_header_once(tmp_path):
    log_path = tmp_path / "metrics_log.csv"
    for _ in range(3):
        metrics_log.append_entry(
            MetricsLogEntry(problem_id=uuid4(), model="m"), path=str(log_path)
        )

    content = log_path.read_text(encoding="utf-8-sig")
    header_line = content.splitlines()[0]
    assert content.count(header_line) == 1
    rows = metrics_log.read_all_rows(str(log_path))
    assert len(rows) == 3
