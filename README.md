# llm-gateway

[![CI](https://github.com/4upokabra/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/4upokabra/llm-gateway/actions/workflows/ci.yml)
[![RAG eval](https://github.com/4upokabra/llm-gateway/actions/workflows/eval.yml/badge.svg)](https://github.com/4upokabra/llm-gateway/actions/workflows/eval.yml)

Шлюз к LLM с API в формате OpenAI. Приложение ходит в один адрес, а шлюз сам решает, к какому провайдеру отправить запрос. Если провайдер упал, запрос уходит к следующему. Повторы отдаются из кэша, лимиты и расход токенов считаются по ключу. Есть RAG: ответы по загруженным документам со ссылками на источники.

**Стек:** Python 3.12, FastAPI, httpx (async), Redis, PostgreSQL + pgvector, Prometheus, Grafana, Docker Compose, k6.

## Что умеет

| | |
|---|---|
| **API в формате OpenAI** | `POST /v1/chat/completions` (и `/v1/chat`), обычный ответ и SSE-стриминг. Работает с официальным SDK, достаточно сменить `base_url`. |
| **Роутинг** | `model: "auto"`: короткие простые запросы уходят в дешёвую цепочку моделей, длинные или с ключевыми словами (`код`, `проанализируй`, `SQL`…) в сильную. Можно сразу назвать цепочку: `cheap` / `strong`. |
| **Fallback** | Таймаут, ошибка соединения, 5xx или 429 переводят запрос на следующего провайдера в цепочке. Ошибки 4xx не ретраятся: запрос сломан сам по себе. Стрим может переключиться только до первого чанка. |
| **Circuit breaker** | 5 ошибок подряд открывают breaker провайдера на 30 с: его пропускают сразу, без ожидания таймаута. Потом проходит один пробный запрос. |
| **Кэш** | Redis, ключ = хэш запроса. Кэшируются только детерминированные запросы (`temperature: 0`) или с заголовком `X-Cache: force`. |
| **Лимиты и учёт** | Token bucket по API-ключу (Lua в Redis), суточная квота токенов. Ключи хранятся хэшами. Расход запросов в Postgres, `GET /v1/usage`. |
| **RAG** | `POST /v1/documents` (PDF, Markdown) → чанки с учётом заголовков → эмбеддинги → pgvector (HNSW). `POST /v1/ask` отвечает только по фрагментам и возвращает цитаты. |
| **Метрики** | Латентность по провайдеру, доля fallback, состояние breaker, токены и стоимость, попадания в кэш. Дашборд Grafana в репозитории. |

## Архитектура

```mermaid
flowchart LR
    C[Клиент / OpenAI SDK] -->|Bearer key| G[gateway<br/>FastAPI]
    G -->|лимиты, кэш| R[(Redis)]
    G -->|ключи, расход, чанки| P[(Postgres + pgvector)]
    G --> RT{Router}
    RT -->|cheap: 1-й| F[Провайдер A]
    RT -.->|fallback| S[Провайдер B]
    RT -.->|breaker открыт: пропуск| F
    G -->|/metrics| PR[Prometheus] --> GR[Grafana]
```

Порядок обработки запроса:
1. Проверка ключа.
2. Лимиты: rpm (token bucket) и суточная квота токенов.
3. Выбор цепочки: `auto` → `cheap` или `strong`.
4. Кэш, если запрос детерминированный.
5. Проход по цепочке провайдеров с учётом их circuit breaker.
6. Запись расхода токенов и стоимости.
7. Ответ клиенту с заголовками `X-Gateway-Provider`, `X-Gateway-Fallbacks`, `X-Cache`.

## Запуск

```bash
cp .env.example .env
docker compose up -d --build
```

Поднимутся шлюз (`:8000`), Postgres с pgvector, Redis, два mock-провайдера (300 мс и 800 мс на ответ), Prometheus (`:9090`) и Grafana (`:3000`, дашборд *llm-gateway*). Ключи настоящих LLM не нужны.

```bash
curl localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-change-me" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Привет!"}]}' -i
```

С официальным SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-key-change-me")
for chunk in client.chat.completions.create(
    model="auto", messages=[{"role": "user", "content": "Что такое RAG?"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
```

RAG:

```bash
curl -F file=@eval/corpus/security.md localhost:8000/v1/documents -H "Authorization: Bearer dev-key-change-me"
curl localhost:8000/v1/ask -H "Authorization: Bearer dev-key-change-me" -H "Content-Type: application/json" \
  -d '{"question": "Как часто нужно менять пароль?"}'
```

**Настоящие провайдеры** (OpenAI, DeepSeek, Gemini): в `.env` задайте `GATEWAY_CONFIG_FILE=providers.example.yaml` и нужные ключи. Провайдер без ключа автоматически выпадает из цепочек.

Тесты и линтеры: `pip install -e ".[dev]" && make lint test`.

## Результаты

Всё измерено в GitHub Actions (раннер 4 vCPU), на mock-провайдерах с задержкой 300 мс (`mock-fast`) и 800 мс (`mock-smart`). Workflow **Benchmark** запускается вручную и воспроизводит все цифры.

### p95 с кэшем и без

| Сценарий (100 RPS, 30 с) | p50 | p95 | p99 | Ошибки |
|---|---|---|---|---|
| Без кэша: каждый запрос идёт к провайдеру | 302 мс | 359 мс | 363 мс | 0% |
| С кэшем: 20 повторяющихся запросов, 2961 попадание из 3001 | 1.1 мс | **1.6 мс** | 269 мс | 0% |

Хвост p99 у варианта с кэшем дают первые промахи: каждый из 20 запросов один раз уходит к провайдеру.

### Провайдер упал

`mock-fast` остановлен на 40 секунд под нагрузкой 50 RPS (`docker compose stop`, клиент получает connection refused):

![провайдер остановлен](docs/bench/failover-down.png)

- Из 5001 запроса ни один не вернулся клиенту с ошибкой: всё ушло на `mock-smart`, и p95 вырос до его задержки (~0.95 с).
- После `docker compose start` трафик вернулся не сразу, а примерно через 20 секунд. Breaker был открыт: пробный запрос раз в 30 секунд ещё застал провайдера лежащим, следующий прошёл.

### Провайдер завис

`mock-fast` отвечает дольше таймаута (3 с). Это худший случай: без breaker каждый запрос ждал бы 3 секунды перед fallback.

![провайдер завис](docs/bench/failover-slow.png)

- Первые секунды p95 около 3.9 с: запросы ждут таймаут.
- После 5 таймаутов подряд breaker открывается, и p95 падает до ~0.95 с: `mock-fast` пропускается сразу.
- Ошибок для клиента 0 из 4955.

### Качество RAG

20 вопросов, сформулированных своими словами, по 6 документам вымышленной компании ([eval/](eval/)). Для каждого вопроса известна правильная секция документа. Workflow **RAG eval** запускается без ключей API.

| Эмбеддинги | hit@1 | hit@3 | MRR |
|---|---|---|---|
| Лексический baseline (feature hashing, слова обрезаны до 6 букв) | 0.55 | 0.65 | 0.625 |
| `paraphrase-multilingual-MiniLM-L12-v2` (fastembed, CPU) | **0.85** | **0.95** | **0.896** |

- **hit@1**: правильная секция пришла первой.
- **hit@3**: она попала в контекст LLM.
- Промахи семантической модели:
  - «Как часто надо обновлять пароль?» → секция «Ноутбуки» из того же документа;
  - «Как вернуть предыдущую версию сервиса?» → правильная секция «Откат» на 3-м месте;
  - «За какое время дежурный обязан ответить?» → «Эскалация» вместо «Время реакции».
- Качество ответов (есть ли в ответе нужные факты и цитаты) проверяется тем же скриптом в режиме `--gateway` с настоящей LLM. Без ключа этот режим не прогонялся, поэтому цифр по ответам здесь нет.

## Конфигурация

[`providers.yaml`](providers.yaml):

```yaml
models:                     # публичное имя -> цепочка fallback
  cheap:
    - {provider: mock-fast, model: mock-small}
    - {provider: mock-smart, model: mock-large}
auto:
  cheap: cheap
  strong: strong
  short_prompt_tokens: 400
  complex_keywords: [код, code, sql, проанализируй, ...]
```

## Что бы улучшил дальше

- **Общий breaker на все воркеры.** Сейчас у каждого процесса gunicorn свой breaker, и каждый сам набирает 5 ошибок. Состояние можно держать в Redis, но тогда на каждый запрос добавится поход в Redis.
- **Точный подсчёт токенов.** Оценка «символы / 4» нужна только для роутинга и квот до ответа. Точнее посчитает `tiktoken` или токенайзер конкретной модели.
- **Семантический кэш.** Похожие по эмбеддингу вопросы получают один ответ. Нужен порог сходства и аккуратность: «отмени заказ» и «не отменяй заказ» близки по эмбеддингу.
- **Гибридный поиск в RAG.** BM25 вместе с вектором и реранкер (cross-encoder) поверх top-20. Промахи выше лечатся именно так.
- **Оценка ответов.** LLM-as-a-judge на фиксированном наборе вопросов в CI с настоящей моделью: доля ответов с нужными фактами и без выдумок.
- **Fallback посреди стрима.** Повторный запрос с уже полученным текстом в промпте («продолжи»). Сейчас при обрыве стрима клиент получает событие с ошибкой.
- **Бюджеты по стоимости**, а не только по токенам: лимит в долларах на ключ и алерт.

## К собесу

Разбор решений и типовые вопросы (async-клиенты и таймауты, circuit breaker, промпт-инжиниринг, чанкинг, метрики качества RAG) собраны в [docs/INTERVIEW.md](docs/INTERVIEW.md).
