"""Run model experiments, select a model and persist production artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import load_config
from src.data import GROUP_COLUMN, TARGET_COLUMN, load_dataset, prepare_data_files
from src.modeling import build_experiment_models, evaluate_model, fit_and_evaluate, split_features_target

LOGGER = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_splits(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    paths = config["data"]["paths"]
    required = [Path(paths[name]) for name in ["full", "train", "validation", "test"]]
    if not all(path.exists() for path in required):
        LOGGER.info("Data files are missing; generating a fresh grouped dataset")
        return prepare_data_files(config, force=True)
    return {name: load_dataset(paths[name]) for name in ["full", "train", "validation", "test"]}


def _experiment_row(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": name,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "fit_time_seconds": metrics["fit_time_seconds"],
        "prediction_time_ms": metrics["prediction_time_ms"],
        "mean_prediction_time_ms": metrics["mean_prediction_time_ms"],
    }


def train_from_config(config_path: str | Path = "configs/config.json") -> dict[str, Any]:
    config = load_config(config_path)
    datasets = _load_splits(config)
    train_data = datasets["train"]
    validation_data = datasets["validation"]
    test_data = datasets["test"]

    x_train, y_train = split_features_target(train_data)
    x_validation, y_validation = split_features_target(validation_data)
    x_test, y_test = split_features_target(test_data)

    models = build_experiment_models(config["model"])
    validation_metrics: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for name, model in models.items():
        LOGGER.info("Training experiment: %s", name)
        metrics = fit_and_evaluate(model, x_train, y_train, x_validation, y_validation)
        validation_metrics[name] = metrics
        rows.append(_experiment_row(name, metrics))

    experiment_table = pd.DataFrame(rows).sort_values(
        ["macro_f1", "mean_prediction_time_ms"], ascending=[False, True]
    ).reset_index(drop=True)
    selected_name = str(experiment_table.iloc[0]["model"])
    selected_model = build_experiment_models(config["model"])[selected_name]

    train_validation = pd.concat([train_data, validation_data], ignore_index=True)
    x_train_validation, y_train_validation = split_features_target(train_validation)
    LOGGER.info("Refitting selected model on train + validation: %s", selected_name)
    selected_model.fit(x_train_validation, y_train_validation)
    test_metrics = evaluate_model(selected_model, x_test, y_test)

    artifacts = config["artifacts"]
    model_path = Path(artifacts["model_path"])
    metrics_path = Path(artifacts["metrics_path"])
    experiments_path = Path(artifacts["experiments_path"])
    metadata_path = Path(artifacts["metadata_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(selected_model, model_path)
    experiment_table.to_csv(experiments_path, index=False)

    split_summary = {
        name: {
            "rows": int(len(frame)),
            "scenarios": int(frame[GROUP_COLUMN].nunique()),
            "target_distribution": {key: int(value) for key, value in frame[TARGET_COLUMN].value_counts().to_dict().items()},
        }
        for name, frame in datasets.items()
    }
    split_groups = {name: set(frame[GROUP_COLUMN]) for name, frame in datasets.items() if name != "full"}
    leakage_checks = {
        "train_validation_overlap": len(split_groups["train"] & split_groups["validation"]),
        "train_test_overlap": len(split_groups["train"] & split_groups["test"]),
        "validation_test_overlap": len(split_groups["validation"] & split_groups["test"]),
    }

    model_hash = _sha256(model_path)
    model_version = f"{selected_name}-{model_hash[:12]}"
    metrics_payload: dict[str, Any] = {
        "project": config["project_name"],
        "random_state": int(config["random_state"]),
        "split_summary": split_summary,
        "leakage_checks": leakage_checks,
        "validation_experiments": validation_metrics,
        "selected_model": selected_name,
        "selection_rule": "Highest validation macro F1; prediction latency is used as a tie-breaker.",
        "test_metrics": test_metrics,
        "model_version": model_version,
    }
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    metadata = {
        "model_version": model_version,
        "selected_model": selected_name,
        "model_sha256": model_hash,
        "features": list(x_train.columns),
        "classes": [str(value) for value in selected_model.classes_],
        "training_rows": int(len(train_validation)),
        "test_rows": int(len(test_data)),
        "config_path": str(config_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    model_card_path = model_path.parent / "model_card.md"
    model_card_path.write_text(
        "# Model card\n\n"
        "## Назначение\n"
        "Классификация приоритета синтетических обращений поддержки: low, medium или high.\n\n"
        "## Данные\n"
        "Синтетические сценарии инцидентов. Связанные перефразировки разделяются по scenario_id, "
        "поэтому один сценарий не попадает одновременно в train, validation и test.\n\n"
        "## Выбранная модель\n"
        f"`{selected_name}`.\n\n"
        "## Качество на неизменяемой test-выборке\n"
        f"- Accuracy: {test_metrics['accuracy']}\n"
        f"- Macro F1: {test_metrics['macro_f1']}\n"
        f"- Weighted F1: {test_metrics['weighted_f1']}\n\n"
        "## Ограничения\n"
        "Данные синтетические; перед реальным использованием необходимы проверка на разрешённых реальных данных, "
        "анализ смещений и настройка бизнес-порогов.\n",
        encoding="utf-8",
    )

    LOGGER.info("Selected model: %s", selected_name)
    LOGGER.info("Test macro F1: %.4f", test_metrics["macro_f1"])
    LOGGER.info("Saved model to %s", model_path)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and select a ticket-priority model")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    metrics = train_from_config(args.config)
    print(
        json.dumps(
            {
                "selected_model": metrics["selected_model"],
                "model_version": metrics["model_version"],
                "test_metrics": metrics["test_metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
