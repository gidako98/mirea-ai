# Модули

- `data.py` — синтетические сценарии и grouped train/validation/test split;
- `modeling.py` — четыре модели, метрики и inference;
- `train.py` — эксперименты, выбор модели, test-оценка и сохранение артефактов;
- `evaluate.py` — повторная оценка только на `data/test.csv`;
- `predict.py` — CLI-предсказание;
- `service.py` — FastAPI, `/health`, `/predict`, `/metrics`, Swagger `/docs`;
- `eda.py`, `visualize_results.py` — воспроизводимые рисунки.
