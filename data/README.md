# Данные

Все CSV-файлы генерируются скриптом `python -m src.data --config configs/config.json --force`.

- `sample_tickets.csv` — полный синтетический набор;
- `train.csv` — обучающая часть;
- `validation.csv` — выбор модели и гиперпараметров;
- `test.csv` — неизменяемая итоговая оценка.

Связанные перефразировки имеют общий `scenario_id`. Разбиение выполняется по `scenario_id`, поэтому сценарии не пересекаются между train, validation и test.
