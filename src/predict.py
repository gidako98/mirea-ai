"""Command-line inference for a trained ticket-priority model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import load_config
from src.modeling import predict_records


def load_records(path: str | Path) -> list[dict[str, Any]]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if isinstance(payload, dict) and "items" in payload:
        payload = payload["items"]
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        return payload
    raise ValueError("Input JSON must be an object, a list of objects, or {'items': [...]}.")


def predict_file(
    input_path: str | Path,
    config_path: str | Path = "configs/config.json",
    output: str | Path | None = None,
) -> list[dict[str, Any]]:
    config = load_config(config_path)
    model_path = Path(config["artifacts"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run `python -m src.train` first.")
    model = joblib.load(model_path)
    records = load_records(input_path)
    predictions = predict_records(model, records)

    if output is not None:
        rows: list[dict[str, Any]] = []
        for source, prediction in zip(records, predictions):
            row = dict(source)
            row["predicted_priority"] = prediction["priority"]
            row["confidence"] = prediction.get("confidence")
            for label, value in prediction.get("probabilities", {}).items():
                row[f"probability_{label}"] = value
            rows.append(row)
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, index=False)
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict ticket priority from JSON")
    parser.add_argument("--input", required=True, help="Input JSON path")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    parser.add_argument("--output", default=None, help="Optional output CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_file(args.input, args.config, args.output)
    print(json.dumps({"predictions": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
