import json
from pathlib import Path

from src.config import load_config
from src.evaluate import evaluate_saved_model
from src.train import train_from_config


def test_training_artifacts_and_test_only_evaluation(tmp_path, monkeypatch):
    source = load_config("configs/config.json")
    source["data"]["scenarios_per_class"] = 12
    source["data"]["variants_per_scenario"] = 2
    source["data"]["paths"] = {
        "full": str(tmp_path / "data" / "all.csv"),
        "train": str(tmp_path / "data" / "train.csv"),
        "validation": str(tmp_path / "data" / "validation.csv"),
        "test": str(tmp_path / "data" / "test.csv"),
    }
    source["artifacts"] = {
        "model_path": str(tmp_path / "artifacts" / "model.joblib"),
        "metrics_path": str(tmp_path / "artifacts" / "metrics.json"),
        "experiments_path": str(tmp_path / "artifacts" / "experiment_results.csv"),
        "metadata_path": str(tmp_path / "artifacts" / "model_metadata.json"),
        "eda_summary_path": str(tmp_path / "artifacts" / "eda_summary.json"),
        "figures_dir": str(tmp_path / "artifacts" / "figures"),
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(source), encoding="utf-8")

    metrics = train_from_config(config_path)
    evaluated = evaluate_saved_model(config_path)

    assert Path(source["artifacts"]["model_path"]).exists()
    assert Path(source["artifacts"]["experiments_path"]).exists()
    assert metrics["leakage_checks"] == {
        "train_validation_overlap": 0,
        "train_test_overlap": 0,
        "validation_test_overlap": 0,
    }
    assert evaluated["macro_f1"] == metrics["test_metrics"]["macro_f1"]
