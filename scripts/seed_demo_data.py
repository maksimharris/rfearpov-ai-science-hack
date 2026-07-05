"""
scripts/seed_demo_data.py

Заполняет базу знаний тестовыми документами по металлургии/материаловедению
(data/raw/demo_*.txt — написаны специально для этого прототипа, не являются
копией какой-либо конкретной публикации) — нужно для DoD раздела 7 ТЗ:
"Retrieval реально работает на локальной embedding-модели и реальных
(хотя бы тестовых) документах — не замокан".

Запуск (из корня проекта, после pip install -r requirements.txt):
    python -m scripts.seed_demo_data

Идемпотентно: повторный запуск создаст новые Source (с новыми id) для тех
же файлов, поэтому обычно достаточно запустить один раз на чистой базе
данных. Если нужно переиндексировать с нуля — удалите data/knowledge_base.db
и data/app_storage.db перед запуском.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from models.schemas import Source, SourceType
from src.config import settings
from src.embeddings.embedder import get_embedder
from src.ingestion.chunking import chunk_text
from src.ingestion.loaders import load_document
from src.retrieval.vector_store import VectorStore
from src.storage.db import get_storage

DEMO_DOCS = [
    {
        "file": "demo_01_niobium_microalloying.txt",
        "title": "Влияние микролегирования ниобием на жаропрочность низколегированных сталей",
        "authors": ["Иванов А.П.", "Петрова С.В."],
        "date": date(2019, 6, 1),
        "source_type": SourceType.article,
        "language": "ru",
    },
    {
        "file": "demo_02_tempering_regime.txt",
        "title": "Оптимизация режима отпуска среднеуглеродистых конструкционных сталей",
        "authors": ["Сидоров К.Н."],
        "date": date(2021, 3, 15),
        "source_type": SourceType.report,
        "language": "ru",
    },
    {
        "file": "demo_03_nitriding_surface.txt",
        "title": "Азотирование как метод повышения износостойкости и усталостной прочности",
        "authors": ["Кузнецова Е.Д.", "Смирнов В.В."],
        "date": date(2020, 11, 1),
        "source_type": SourceType.article,
        "language": "ru",
    },
    {
        "file": "demo_04_grain_refinement.txt",
        "title": "Измельчение зерна алюминиевых сплавов модифицированием расплава",
        "authors": ["Морозов И.И."],
        "date": date(2018, 9, 20),
        "source_type": SourceType.experiment_data,
        "language": "ru",
    },
    {
        # ТЗ v2, раздел 3b: тестовый корпус минимум по одному документу на
        # трёх языках (ru/en/zh) — этот и следующий документ покрывают
        # английский и китайский, тематика химия/металлургия (не полимеры).
        "file": "demo_05_corrosion_inhibitor_en.txt",
        "title": "Effect of Imidazoline-Based Corrosion Inhibitors on Carbon Steel in Acidic Media",
        "authors": ["J. Whitfield", "R. Alvarez"],
        "date": date(2022, 2, 10),
        "source_type": SourceType.article,
        "language": "en",
    },
    {
        "file": "demo_06_steel_quenching_zh.txt",
        "title": "水淬工艺参数对中碳钢淬透性影响的研究",
        "authors": ["王强", "李明"],
        "date": date(2020, 5, 18),
        "source_type": SourceType.experiment_data,
        "language": "zh",
    },
]


def main() -> None:
    settings.ensure_data_dirs()
    storage = get_storage()
    vector_store = VectorStore(embedder=get_embedder())

    raw_dir = Path(settings.raw_docs_dir)
    demo_source_dir = Path(__file__).resolve().parent.parent / "data" / "raw"

    for doc in DEMO_DOCS:
        src_path = demo_source_dir / doc["file"]
        if not src_path.exists():
            print(f"[пропуск] файл не найден: {src_path}")
            continue

        text = load_document(src_path)
        source = Source(
            title=doc["title"],
            authors=doc["authors"],
            date=doc["date"],
            source_type=doc["source_type"],
            language=doc["language"],
            file_path=str(src_path),
        )
        chunks = chunk_text(text, source_id=source.id)
        vector_store.add_chunks(chunks)
        storage.save_source(source)
        print(f"[ok] {doc['title']} -> {len(chunks)} чанков")

    print(f"Готово. Всего чанков в индексе: {vector_store.count()}")


if __name__ == "__main__":
    main()
