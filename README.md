# Фабрика гипотез

Прототип системы генерации и ранжирования научно-технических гипотез для
материаловедения/металлургии: пользователь описывает целевую проблему
(например, «повысить жаропрочность сплава на 15%»), система находит
релевантные фрагменты в загруженной базе знаний (реальный локальный
embedding-поиск через Chroma), генерирует гипотезы с обоснованиями и
ранжирует их по настраиваемым критериям (новизна, бизнес-эффект,
реализуемость, риск). Эксперт просматривает ранжированный список и
подтверждает или отклоняет гипотезы — это повышает доверие к
использованным источникам.

> **Важно:** реальный вызов LLM в этой версии не подключён (см. раздел
> [«Как подключить реальный LLM»](#как-подключить-реальный-llm) ниже).
> Генерация гипотез, обоснований и извлечение сущностей работают на
> `MockLLMClient` — детерминированной локальной имитации без сети,
> тематически заточенной под материаловедение/металлургию. Retrieval
> (поиск по базе знаний) при этом полностью реальный: используется
> настоящая эмбеддинг-модель и настоящая векторная БД.

## Статус деплоя

Система **пока не задеплоена по публичной ссылке** — подробности, причина
и чек-лист см. в [`docs/deployment.md`](docs/deployment.md). Также см.
[`docs/decisions.md`](docs/decisions.md) — там же зафиксировано, что код
не был исполнен (нет доступа к исполняемой среде на момент разработки),
поэтому перед реальным использованием нужно пройти шаги из раздела
«Быстрый старт» ниже и убедиться, что всё действительно работает.

## Быстрый старт (Docker, рекомендуется)

```bash
cp env.example .env        # уже подготовлен .env с LLM_PROVIDER=mock — можно использовать как есть
docker-compose up --build
```

- Backend (FastAPI, документация Swagger): http://localhost:8000/docs
- Frontend (Streamlit): http://localhost:8501

Чтобы в базе знаний сразу были тестовые документы для проверки retrieval:

```bash
docker-compose exec backend python -m scripts.seed_demo_data
```

## Быстрый старт (без Docker)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp env.example .env
python -m scripts.seed_demo_data      # наполнить базу знаний тестовыми документами
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
streamlit run frontend/app.py --server.port 8501
```

## Тесты

```bash
pytest                        # быстрые тесты (не требуют интернета/загрузки моделей)
RUN_SLOW_TESTS=1 pytest -m slow   # тесты реального embedding+retrieval (нужен интернет при первом запуске)
```

## Структура проекта

```
models/schemas.py          — единая модель данных (pydantic), контракт между всеми модулями
src/config.py               — чтение конфигурации из .env
src/llm/                    — LLMClient (абстракция), MockLLMClient, заготовка YandexLLMClient
src/ingestion/               — загрузка (.txt/.pdf/.docx/.csv) и чанкинг документов
src/embeddings/               — обёртка над sentence-transformers (реальная embedding-модель)
src/retrieval/                — Chroma (persistent) + multi-query retrieval
src/ranking/                  — взвешенное ранжирование + оценка неопределённости
src/storage/                   — SQLite-хранилище (problems/sources/entities/hypotheses/feedback)
src/feedback/                  — приём фидбэка эксперта, обновление trust_weight источников
src/metrics/                   — CSV-лог метрик генерации (раздел 5 ТЗ)
src/rag_core/                  — оркестрация полного пайплайна генерации
src/api/                       — FastAPI-приложение и роуты
frontend/app.py                — Streamlit UI
scripts/export_metrics.py      — экспорт лога метрик в .xlsx (лист «Лог запросов»)
scripts/seed_demo_data.py      — наполнение базы знаний тестовыми документами
data/raw/demo_*.txt             — тестовые документы по металлургии для демо retrieval
tests/                          — pytest
docs/decisions.md               — архитектурные решения и допущения
docs/deployment.md              — статус и инструкция по деплою
```

## Логирование метрик (раздел 5 ТЗ)

Каждый вызов `POST /generate` пишет одну строку в `data/metrics_log.csv`
(поля — см. `models.schemas.MetricsLogEntry`): токены, стоимость (для мока
— условная оценка по длине текста, помечено `is_mock=true`), число попыток
до валидного JSON, число сгенерированных/обоснованных/прошедших проверку
гипотез и т.д. При получении фидбэка (`POST /feedback`) в этой же строке
пересчитываются `confirmed_count`/`rejected_count`.

Экспорт в формат, готовый для вставки в лист «Лог запросов»
`metrics_hypothesis_factory.xlsx`:

```bash
python -m scripts.export_metrics
# или через API:
curl http://localhost:8000/metrics/export -o metrics_export.xlsx
```

**Оговорка:** файл `metrics_hypothesis_factory.xlsx` отсутствовал в
каталоге проекта на момент разработки — названия столбцов при экспорте
основаны на дословном перечислении полей из текста ТЗ, а не сверены один в
один с оригинальным файлом. См. `docs/decisions.md`, п.1, что нужно
поправить, когда файл появится.

## Как подключить реальный LLM

Сейчас `LLM_PROVIDER=mock` в `.env` — все гипотезы генерируются локально,
без сети и без затрат. Когда вы купите доступ к LLM (например, Yandex AI
Studio или Anthropic), подключение займёт примерно **10-15 минут**:

1. **Получите API-ключ** у выбранного провайдера:
   - Yandex AI Studio / Yandex Foundation Models:
     https://yandex.cloud/ru/docs/foundation-models/
   - Anthropic (Claude): https://docs.claude.com/
2. **Впишите ключ в `.env`** (не в `env.example` — этот файл только
   шаблон и не должен содержать реальных секретов):
   ```
   YANDEX_API_KEY=ваш_ключ        # если выбрали Yandex
   # или
   ANTHROPIC_API_KEY=ваш_ключ     # если выбрали Anthropic/Claude
   ```
3. **Реализуйте два метода** в `src/llm/client.py`, класс
   `YandexLLMClient` (переименуйте класс при желании, если провайдер
   другой): `generate_hypotheses(...)` и `extract_entities(...)`.
   Внутри класса уже есть docstring-подсказка со структурой запроса и
   ссылкой на документацию — нужно превратить комментарий в реальный
   вызов SDK провайдера и распарсить ответ в `list[Hypothesis]` /
   `list[Entity]` (используйте structured output/function calling с
   JSON-схемой из `Hypothesis.model_json_schema()`, чтобы не парсить
   свободный текст руками). Обязательно проставьте `is_mock=False` в
   возвращаемых метриках вызова.
4. **Переключите провайдера** в `.env`:
   ```
   LLM_PROVIDER=yandex
   ```
   (или `anthropic`/`real` — см. `src/llm/factory.py::_SUPPORTED_REAL_PROVIDERS`,
   при необходимости добавьте туда имя своего провайдера).
5. Перезапустите backend (`docker-compose restart backend` или
   `docker-compose up -d --build backend`). Готово — `/generate` теперь
   будет вызывать реальный LLM.

**Пока `YandexLLMClient` не реализован, переключение `LLM_PROVIDER` на
что-либо кроме `mock` приведёт к ошибке `NotImplementedError` при первом
вызове `/generate` — это ожидаемое поведение, а не баг** (раздел 4 ТЗ:
система не должна случайно делать платные вызовы до того, как пользователь
сам решит подключить провайдера).

## Известные ограничения

См. `docs/decisions.md`, раздел 11 — коротко: нет аутентификации на
API/UI, SQLite не рассчитана на несколько worker-процессов одновременно,
нет rate-limiting. Всё это осознанно вне scope этой сессии (раздел 8 ТЗ).
