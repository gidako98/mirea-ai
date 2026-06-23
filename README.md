# Ticket Priority Triage

Итоговый проект по курсу «Инженерия искусственного интеллекта».

- **Автор:** Ходеев Евгений Игоревич
- **Группа:** ФВБО-01-22
- **Контакт:** @legendjeka
- **Репозиторий:** https://github.com/gidako98/mirea-ai/tree/main/project

## 1. Цель и идея

Проект реализует end-to-end сервис для автоматической предварительной классификации обращений поддержки по приоритету: `low`, `medium` или `high`.

Входные данные:

- текст обращения;
- канал поступления;
- тариф клиента;
- зона продукта;
- число затронутых пользователей;
- возраст аккаунта;
- признак production-среды;
- наличие workaround.

Данные полностью синтетические. Метка не выбирается напрямую перед созданием признаков: сначала генерируется сценарий инцидента, затем его приоритет вычисляется по масштабу, типу проблемы, production-контексту и наличию обходного решения. Несколько перефразировок одного сценария объединяются `scenario_id` и всегда попадают только в один split.

## 2. Что реализовано

```text
project/
├── artifacts/                  # модель, метрики, таблица экспериментов, графики
├── configs/                    # config.json и .env.example
├── data/                       # полный набор и train/validation/test
├── examples/                   # пример API/CLI-запроса
├── notebooks/                  # выполненные EDA и experiments notebooks
├── src/                        # код данных, моделей, обучения, API и визуализации
├── tests/                      # unit + HTTP smoke tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── report.md
├── requirements.txt
├── SECURITY.md
└── self-checklist.md
```

Ключевые инженерные решения:

- grouped train/validation/test split без пересечения `scenario_id`;
- четыре модели: Dummy, Naive Bayes, text-only Logistic Regression, full Logistic Regression;
- выбор модели только по validation Macro F1;
- единственная итоговая оценка выбранной модели на held-out test;
- FastAPI с `/health`, `/predict`, `/metrics` и Swagger UI `/docs`;
- строгая Pydantic-валидация запросов;
- логи request ID, status и latency без записи текста обращения;
- Dockerfile, `.dockerignore`, конфиги и переменные окружения;
- тестирование реальных HTTP endpoints через `TestClient`.

## 3. Установка

Рекомендуется Python 3.11.

### Git Bash

```bash
cd /c/Dev/mirea-ai/project
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### PowerShell

```powershell
cd C:\Dev\mirea-ai\project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Полное воспроизведение

Все команды выполняются из папки `project/`.

```bash
python -m src.data --config configs/config.json --force
python -m src.train --config configs/config.json
python -m src.eda --config configs/config.json
python -m src.visualize_results --config configs/config.json
pytest -q
```

Результат обучения сохраняется в:

- `artifacts/model.joblib`;
- `artifacts/model_metadata.json`;
- `artifacts/metrics.json`;
- `artifacts/experiment_results.csv`;
- `artifacts/figures/`.

## 5. Результаты

Validation-эксперименты:

| Модель | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy most frequent | 0.3333 | 0.1667 |
| TF-IDF + Naive Bayes | 0.5750 | 0.5606 |
| TF-IDF + Logistic Regression | 0.7500 | 0.7217 |
| TF-IDF + structured features + Logistic Regression | **0.7750** | **0.7744** |

Выбрана последняя модель. После переобучения на `train + validation` она получила на изолированной test-выборке:

- Accuracy: **0.7197**;
- Macro F1: **0.7077**;
- Weighted F1: **0.7077**.

Test-метрика ниже validation-метрики, что ожидаемо при проверке на новых сценариях. Это существенно честнее прежней оценки на случайно перемешанных повторяющихся формулировках.

## 6. CLI-предсказание

```bash
python -m src.predict \
  --input examples/sample_input.json \
  --output artifacts/sample_predictions.csv
```

## 7. Запуск API

```bash
python -m src.service --config configs/config.json
```

После запуска:

- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI: http://127.0.0.1:8000/openapi.json
- Health-check: http://127.0.0.1:8000/health
- Runtime metrics: http://127.0.0.1:8000/metrics

### Git Bash: проверка API

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_input.json

curl http://127.0.0.1:8000/metrics
```

### PowerShell: проверка API

```powershell
curl.exe http://127.0.0.1:8000/health

curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d "@examples/sample_input.json"

curl.exe http://127.0.0.1:8000/metrics
```

Пример ответа `/predict`:

```json
{
  "count": 2,
  "model_version": "tfidf_structured_logistic_regression-...",
  "predictions": [
    {
      "priority": "high",
      "confidence": 0.91,
      "probabilities": {"high": 0.91, "low": 0.01, "medium": 0.08}
    }
  ]
}
```

Числа зависят от входа, но формат стабилен.

## 8. Docker

```bash
docker build -t ticket-priority-triage .
docker run --rm -p 8000:8000 ticket-priority-triage
```

## 9. Тесты

```bash
pytest -q
```

Тесты проверяют:

- разнообразие синтетических данных;
- отсутствие scenario leakage;
- преимущество модели над baseline на новых сценариях;
- корректный inference;
- создание артефактов;
- оценку именно на `data/test.csv`;
- `/health`, `/predict`, `/metrics`, `/docs` и ошибки валидации.

## 10. Демонстрация на защите

1. Показать `artifacts/figures/target_distribution.png` и grouped split.
2. Открыть `artifacts/experiment_results.csv` и объяснить выбор модели.
3. Запустить `pytest -q`.
4. Запустить сервис.
5. Открыть `/docs`.
6. Выполнить запросы `/health`, `/predict`, `/metrics`.
7. Показать, что в ответе есть `model_version`, вероятности и confidence.

## 11. Ограничения

- данные синтетические и не подтверждают готовность к реальной эксплуатации;
- средний класс сложнее отделить от соседних классов;
- нет авторизации, rate limiting и внешнего мониторинга;
- runtime-метрики хранятся только в памяти процесса;
- трансформер не включён, чтобы проект оставался полностью автономным и воспроизводимым без загрузки внешних весов.
