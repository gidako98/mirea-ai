"""Evaluate the saved production model only on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

from src.config import load_config
from src.data import load_dataset
from src.modeling import evaluate_model, split_features_target


def evaluate_saved_model(config_path: str | Path = "configs/config.json") -> dict[str, Any]:
    config = load_config(config_path)
    model_path = Path(config["artifacts"]["model_path"])
    test_path = Path(config["data"]["paths"]["test"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run `python -m src.train` first.")
    model = joblib.load(model_path)
    test_data = load_dataset(test_path)
    x_test, y_test = split_features_target(test_data)
    return evaluate_model(model, x_test, y_test)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the saved model on data/test.csv")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(evaluate_saved_model(args.config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
