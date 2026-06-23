# Самопроверка проекта

| № | Критерий | Да/Нет | Где смотреть |
|---:|---|:---:|---|
| 1 | Сервис запускается по README и работает | Да | `README.md`, `src/service.py` |
| 2 | `/predict` использует реальную модель | Да | `artifacts/model.joblib`, `src/service.py` |
| 3 | Есть EDA и эксперимент с метриками | Да | `notebooks/01_eda.ipynb`, `notebooks/02_experiments.ipynb` |
| 4 | Есть baseline и улучшенные модели | Да | `src/modeling.py`, `artifacts/experiment_results.csv` |
| 5 | Код структурирован в `src/` | Да | `src/` |
| 6 | Есть Dockerfile и воспроизводимый deploy | Да | `Dockerfile`, `.dockerignore`, `README.md` |
| 7 | Есть `.env.example`, секретов нет | Да | `configs/.env.example`, `.gitignore`, `SECURITY.md` |
| 8 | Есть логи, `/health` и метрики | Да | `src/service.py`, `/health`, `/metrics` |
| 9 | Выбор финальной модели обоснован | Да | `report.md`, `artifacts/metrics.json` |
| 10 | README и отчёт описывают демонстрацию | Да | `README.md`, `report.md` |

## Дополнительная инженерная проверка

| Проверка | Статус | Подтверждение |
|---|:---:|---|
| Нет пересечения `scenario_id` между split | Да | `artifacts/metrics.json`, `tests/test_data.py` |
| Test не используется для выбора модели | Да | `src/train.py` |
| `evaluate.py` читает только `data/test.csv` | Да | `src/evaluate.py`, тест pipeline |
| API имеет строгую схему | Да | Pydantic-модели в `src/service.py` |
| Есть реальный HTTP smoke-test | Да | `tests/test_service.py` |
| Есть Swagger/OpenAPI | Да | `/docs`, `/openapi.json` |
| Отсутствуют `.git`, `.venv` и кэши в архиве | Да | проверка структуры перед упаковкой |
| Данные синтетические и без PII | Да | `src/data.py`, `SECURITY.md` |

## Честная самооценка

Формально выполнены 10 из 10 пунктов основного чеклиста. Ограничения проекта явно указаны: синтетические данные, отсутствие внешнего мониторинга и проверки на реальном потоке.
