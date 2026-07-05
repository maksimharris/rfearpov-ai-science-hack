# Фабрика гипотез

Прототип системы генерации и ранжирования научно-технических гипотез для
материаловедения/металлургии и химии: пользователь описывает целевую
проблему (например, «повысить жаропрочность сплава на 15%»), система
находит релевантные фрагменты в загруженной базе знаний (реальный локальный
embedding-поиск через Chroma), проходит 5-этапный процесс анализа (разбор
предметной области -> допущения -> противоречия и пробелы -> ранжированные
гипотезы с картой верификации), а эксперт подтверждает или отклоняет
гипотезы — это повышает доверие (`trust_weight`) к использованным
источникам и влияет на будущий retrieval.

> **LLM:** по умолчанию `LLM_PROVIDER=yandex` — реальный вызов Yandex AI
> Studio (Qwen3-235B-A22B-FP8). Нужно только вписать свой
> `YANDEX_CLOUD_API_KEY`/`YANDEX_CLOUD_FOLDER` в `.env` (см.
> [«Как сменить модель/провайдера»](#как-сменить-модельпровайдера)).
> `MockLLMClient` (детерминированная локальная имитация без сети и без
> затрат) никуда не делся — используется в автотестах (`pytest`) и как
> ручной fallback (`LLM_PROVIDER=mock`), если ключ Yandex временно
> недоступен, но НЕ является поведением приложения по умолчанию.
> Retrieval при этом **всегда** реальный: настоящая мультиязычная
> embedding-модель и настоящая векторная БД, независимо от LLM_PROVIDER.

## Быстрый локальный запуск

```bash
cp env.example .env
# откройте .env и впишите свои YANDEX_CLOUD_API_KEY / YANDEX_CLOUD_FOLDER
# (см. раздел "Как сменить модель/провайдера" ниже) — без них backend
# упадёт с понятной ошибкой при первом вызове /generate.
docker-compose up --build
docker-compose exec backend python -m scripts.seed_demo_data   # тестовые документы ru/en/zh
```

- Backend (FastAPI, Swagger): http://localhost:8000/docs
- Frontend (Streamlit): http://localhost:8501

Без Docker:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp env.example .env   # и впишите свой Yandex-ключ, см. выше
python -m scripts.seed_demo_data
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
streamlit run frontend/app.py --server.port 8501
```

Если ключа под рукой пока нет — временно поставьте `LLM_PROVIDER=mock` в
`.env`, чтобы проверить UI/retrieval/фидбэк без реального LLM.

**Перед деплоем** обязательно пройдите проверку из
[`docs/local_test_report.md`](docs/local_test_report.md) — там же список
шагов, которые стоит подтвердить именно на вашей машине (реальная
embedding-модель качает веса при первом запуске, ~470 МБ).

## Тесты

```bash
pytest -q                        # быстрые тесты на MockLLMClient (не требуют интернета/ключа Yandex)
RUN_SLOW_TESTS=1 pytest -q tests/test_embeddings_and_retrieval.py   # реальный embedding+retrieval
```

Автотесты всегда используют `MockLLMClient` (детерминированно, без
расходов на реальные вызовы) независимо от `LLM_PROVIDER` в `.env` —
`llm_client_dependency` в тестах подменяется явно. Текущий статус (см.
`docs/local_test_report.md` для деталей): 35 passed + 2 skipped (по
дизайну, нужен `RUN_SLOW_TESTS=1`) в песочнице разработки без Docker; на
машине пользователя со всеми зависимостями должны проходить все 38.

## Структура проекта

```
models/schemas.py            — единая модель данных (pydantic), контракт между всеми модулями
src/config.py                 — чтение конфигурации из .env
src/llm/
  client.py                    — LLMClient (абстракция), MockLLMClient, YandexLLMClient
  yandex_prompt.py              — системный промпт для реального LLM (5-этапный процесс, Приложение A ТЗ v2)
  mock_data.py                  — детерминированные архетипы гипотез (ru/en/zh, металлургия+химия)
  factory.py                    — выбор клиента по LLM_PROVIDER (по умолчанию yandex)
src/ingestion/                 — загрузка (.txt/.pdf/.docx/.csv), чанкинг, определение языка (ru/en/zh)
src/embeddings/                 — обёртка над sentence-transformers (реальная embedding-модель)
src/retrieval/                  — Chroma (persistent) + multi-query + trust-взвешенный retrieval
src/ranking/                    — взвешенное ранжирование + оценка неопределённости
src/storage/                     — SQLite-хранилище (problems/sources/entities/hypotheses/feedback)
src/feedback/
  feedback_store.py               — приём фидбэка эксперта
  retraining_loop.py               — обновление trust_weight источников по фидбэку
src/metrics/                     — CSV-лог метрик генерации (раздел 5 ТЗ)
src/rag_core/                     — оркестрация полного пайплайна: retrieval -> проверка достаточности -> LLM -> ранжирование -> метрики
src/api/                          — FastAPI-приложение и роуты (/generate, /rerank, /sources, /feedback, /metrics)
frontend/app.py                   — Streamlit UI
scripts/export_metrics.py         — экспорт лога метрик в копию реального metrics_hypothesis_factory.xlsx
scripts/seed_demo_data.py         — наполнение базы знаний тестовыми документами (ru/en/zh)
data/raw/demo_*.txt                — тестовые документы для демо retrieval
tests/                             — pytest (юнит + сквозные API-тесты, всегда на MockLLMClient)
docs/decisions.md                  — архитектурные решения и допущения (v1 + v2)
docs/deployment.md                 — статус и инструкция по деплою
docs/local_test_report.md          — результаты обязательной локальной проверки перед деплоем (ТЗ v2)
```

## Логирование метрик (раздел 5 ТЗ)

Каждый вызов `POST /generate` пишет одну строку в `data/metrics_log.csv`
(поля — см. `models.schemas.MetricsLogEntry`): токены, стоимость в рублях
(для мока — условная оценка по длине текста, помечено `is_mock=true`; для
реального Yandex-вызова — по фактическим токенам и тарифу из `.env`),
число попыток до валидного JSON, число сгенерированных/обоснованных/
прошедших проверку гипотез и т.д. При получении фидбэка (`POST /feedback`)
в этой же строке пересчитываются `confirmed_count`/`rejected_count`.

Экспорт **в копию реального** `metrics_hypothesis_factory.xlsx` (заголовки
сверены один в один с листом «Лог запросов», строки-примеры 4-6 и листы
«Дашборд»/«Тарифы и допущения» сохраняются):

```bash
python -m scripts.export_metrics
# или через API:
curl http://localhost:8000/metrics/export -o metrics_export.xlsx
```

## Как сменить модель/провайдера

Провайдер выбирается переменной `LLM_PROVIDER` в `.env`:

| `LLM_PROVIDER` | Поведение |
|---|---|
| `yandex` (по умолчанию, или `real`) | `YandexLLMClient` — реальный вызов Yandex AI Studio |
| `mock` | `MockLLMClient` — без сети, без затрат, детерминированные архетипы гипотез (используется во всех автотестах) |

### Настройка реального LLM (Yandex AI Studio)

1. Получите/используйте свой API-ключ и `folder_id` в консоли Yandex Cloud
   (AI Studio / Foundation Models): https://yandex.cloud/ru/docs/foundation-models/
2. **Впишите их только в `.env`, открыв файл напрямую в редакторе на своей
   машине** (никогда не в `env.example`, код, README или чат — см.
   критическое требование в `env.example` и `docs/decisions.md`, раздел
   v2.9):
   ```
   YANDEX_CLOUD_API_KEY=ваш_ключ
   YANDEX_CLOUD_FOLDER=ваш_folder_id
   LLM_PROVIDER=yandex
   ```
3. (Опционально) смените модель — по умолчанию
   `YANDEX_CLOUD_MODEL=qwen3-235b-a22b-fp8/latest`. Любая другая модель,
   доступная в вашем каталоге Yandex AI Studio через Responses API,
   подставляется тем же образом (`gpt://{folder_id}/{model_name}` внутри
   `src/llm/client.py::YandexLLMClient`).
4. Перезапустите backend:
   ```
   docker-compose restart backend
   # или: docker-compose up -d --build backend
   # без Docker: перезапустите процесс uvicorn
   ```
5. Проверьте: `GET /health` должен показать `llm_provider: "yandex"`, а
   первый вызов `/generate` — появиться в `/metrics/log` со строкой,
   где `model="Pro"` и `is_mock=false`.

Если ключ не задан, а `LLM_PROVIDER=yandex` — при первом вызове
`/generate` вернётся понятная ошибка (`YandexLLMClient требует
YANDEX_CLOUD_API_KEY и YANDEX_CLOUD_FOLDER`), а не тихий сбой; система не
делает платные вызовы без явно заданного ключа.

### Временный откат на mock (без ключа)

Если нужно проверить UI/retrieval/фидбэк без реального LLM (например, ключ
закончился по лимиту или временно недоступен) — поставьте `LLM_PROVIDER=mock`
в `.env` и перезапустите backend. Все остальные компоненты (retrieval,
ranking, фидбэк, метрики) работают одинаково в обоих режимах — отличается
только источник самих гипотез.

### Подключение другого провайдера (не Yandex)

`src/llm/client.py::LLMClient` — абстрактный базовый класс с одним методом
`generate_hypotheses(request, chunks, sources_by_id) -> (GenerationResponse,
GenerationCallStats)`. Чтобы добавить, например, Anthropic/Claude:
реализуйте новый класс по этому контракту (используйте JSON-схему
`GenerationResponse.model_json_schema()` для structured output/tool use,
чтобы не парсить свободный текст руками), зарегистрируйте его в
`src/llm/factory.py::get_llm_client()` по имени провайдера.

## Известные ограничения

См. `docs/decisions.md`, раздел 11 — коротко: нет аутентификации на
API/UI, SQLite не рассчитана на несколько worker-процессов одновременно,
нет rate-limiting (особенно важно теперь, когда `/generate` по умолчанию
вызывает платный реальный LLM). Всё это осознанно вне scope прототипа.
