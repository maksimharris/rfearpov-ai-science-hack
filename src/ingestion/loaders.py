"""
src/ingestion/loaders.py

Загрузка "сырого" текста из файлов документов базы знаний. Поддерживаются
форматы .txt, .md, .pdf, .docx, .csv (см. requirements.txt: pypdf,
python-docx, pandas — все уже были в черновике зависимостей).

Никаких сетевых вызовов здесь нет — только локальный парсинг файлов.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class UnsupportedFileTypeError(ValueError):
    pass


def load_txt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_pdf(path: str | Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text = []
    for page in reader.pages:
        pages_text.append(page.extract_text() or "")
    return "\n\n".join(pages_text)


def load_docx(path: str | Path) -> str:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def load_csv(path: str | Path) -> str:
    df = pd.read_csv(path)
    # Плоское текстовое представление таблицы: заголовок + построчно "колонка=значение",
    # чтобы табличные экспериментальные данные (п. requirements.txt: "работа с CSV/
    # табличными экспериментальными данными") тоже можно было чанковать и эмбеддить как текст.
    lines = [f"Колонки: {', '.join(map(str, df.columns))}"]
    for _, row in df.iterrows():
        lines.append("; ".join(f"{col}={row[col]}" for col in df.columns))
    return "\n".join(lines)


_LOADERS = {
    ".txt": load_txt,
    ".md": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
}


def load_document(path: str | Path) -> str:
    """Определяет формат файла по расширению и возвращает извлечённый
    текст. Бросает UnsupportedFileTypeError для неподдерживаемых форматов."""
    suffix = Path(path).suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise UnsupportedFileTypeError(
            f"Формат {suffix!r} не поддерживается. Поддерживаются: {sorted(_LOADERS)}"
        )
    return loader(path)


def supported_extensions() -> list[str]:
    return sorted(_LOADERS.keys())
