"""
src/storage/db.py

Персистентное хранилище структурированных объектов (TargetProblem, Source,
Entity, Hypothesis, FeedbackEntry) в SQLite. Выбор SQLite задокументирован
в docs/decisions.md (раздел 5 ТЗ предлагал на выбор CSV-лог или таблицу в
SQLite для метрик; для основных сущностей решили тоже использовать SQLite —
том ./data персистентен между пересборками контейнера, см. docker-compose.yml).

Подход: каждая таблица хранит id (TEXT PRIMARY KEY) + полный JSON-дамп
pydantic-модели в колонке data, плюс несколько проиндексированных колонок
для типичных запросов (problem_id, request_id, hypothesis_id). Это
осознанное упрощение для прототипа — не полноценная реляционная схема
(см. docs/decisions.md, "Production-уровень" вне scope раздела 8 ТЗ).
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from uuid import UUID

from models.schemas import Entity, FeedbackEntry, Hypothesis, Source, TargetProblem
from src.config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS problems (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    problem_id TEXT NOT NULL,
    request_id TEXT,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hypotheses_problem ON hypotheses(problem_id);
CREATE INDEX IF NOT EXISTS idx_hypotheses_request ON hypotheses(request_id);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    hypothesis_id TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_hypothesis ON feedback(hypothesis_id);
"""


class Storage:
    """Тонкая обёртка над sqlite3. Не потокобезопасна для параллельной
    записи из нескольких процессов (uvicorn с одним воркером — ок для
    прототипа); внутри процесса защищена простым threading.Lock."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or settings.sqlite_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # --- problems ---

    def save_problem(self, problem: TargetProblem) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO problems (id, data) VALUES (?, ?)",
                (str(problem.id), problem.model_dump_json()),
            )
            self._conn.commit()

    def get_problem(self, problem_id: UUID) -> TargetProblem | None:
        row = self._conn.execute(
            "SELECT data FROM problems WHERE id = ?", (str(problem_id),)
        ).fetchone()
        return TargetProblem.model_validate_json(row[0]) if row else None

    # --- sources ---

    def save_source(self, source: Source) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO sources (id, data) VALUES (?, ?)",
                (str(source.id), source.model_dump_json()),
            )
            self._conn.commit()

    def get_source(self, source_id: UUID) -> Source | None:
        row = self._conn.execute(
            "SELECT data FROM sources WHERE id = ?", (str(source_id),)
        ).fetchone()
        return Source.model_validate_json(row[0]) if row else None

    def get_sources_by_ids(self, ids: list[UUID]) -> dict[UUID, Source]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT data FROM sources WHERE id IN ({placeholders})",
            [str(i) for i in ids],
        ).fetchall()
        sources = [Source.model_validate_json(r[0]) for r in rows]
        return {s.id: s for s in sources}

    def list_sources(self) -> list[Source]:
        rows = self._conn.execute("SELECT data FROM sources").fetchall()
        return [Source.model_validate_json(r[0]) for r in rows]

    # --- entities ---

    def save_entities(self, entities: list[Entity]) -> None:
        if not entities:
            return
        with self._lock:
            for e in entities:
                self._conn.execute(
                    "INSERT OR REPLACE INTO entities (id, data) VALUES (?, ?)",
                    (str(e.id), e.model_dump_json()),
                )
            self._conn.commit()

    def list_entities(self) -> list[Entity]:
        rows = self._conn.execute("SELECT data FROM entities").fetchall()
        return [Entity.model_validate_json(r[0]) for r in rows]

    # --- hypotheses ---

    def save_hypotheses(self, hypotheses: list[Hypothesis]) -> None:
        if not hypotheses:
            return
        with self._lock:
            for h in hypotheses:
                self._conn.execute(
                    "INSERT OR REPLACE INTO hypotheses (id, problem_id, request_id, data) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        str(h.id),
                        str(h.problem_id),
                        str(h.request_id) if h.request_id else None,
                        h.model_dump_json(),
                    ),
                )
            self._conn.commit()

    def update_hypothesis(self, hypothesis: Hypothesis) -> None:
        self.save_hypotheses([hypothesis])

    def get_hypothesis(self, hypothesis_id: UUID) -> Hypothesis | None:
        row = self._conn.execute(
            "SELECT data FROM hypotheses WHERE id = ?", (str(hypothesis_id),)
        ).fetchone()
        return Hypothesis.model_validate_json(row[0]) if row else None

    def get_hypotheses_by_problem(self, problem_id: UUID) -> list[Hypothesis]:
        rows = self._conn.execute(
            "SELECT data FROM hypotheses WHERE problem_id = ?", (str(problem_id),)
        ).fetchall()
        return [Hypothesis.model_validate_json(r[0]) for r in rows]

    def get_hypotheses_by_request(self, request_id: UUID) -> list[Hypothesis]:
        rows = self._conn.execute(
            "SELECT data FROM hypotheses WHERE request_id = ?", (str(request_id),)
        ).fetchall()
        return [Hypothesis.model_validate_json(r[0]) for r in rows]

    # --- feedback ---

    def save_feedback(self, entry: FeedbackEntry) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO feedback (id, hypothesis_id, data) VALUES (?, ?, ?)",
                (str(entry.id), str(entry.hypothesis_id), entry.model_dump_json()),
            )
            self._conn.commit()

    def list_feedback_for_hypothesis(self, hypothesis_id: UUID) -> list[FeedbackEntry]:
        rows = self._conn.execute(
            "SELECT data FROM feedback WHERE hypothesis_id = ? ORDER BY rowid",
            (str(hypothesis_id),),
        ).fetchall()
        return [FeedbackEntry.model_validate_json(r[0]) for r in rows]


_storage_singleton: Storage | None = None


def get_storage() -> Storage:
    global _storage_singleton
    if _storage_singleton is None:
        _storage_singleton = Storage()
    return _storage_singleton
