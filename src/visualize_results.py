"""Create experiment and confusion-matrix figures from saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config


def generate_result_figures(config_path: str | Path = "configs/config.json") -> list[Path]:
    config = load_config(config_path)
    artifacts = config["artifacts"]
    figures_dir = Path(artifacts["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    experiments = pd.read_csv(artifacts["experiments_path"])
    ordered = experiments.sort_values("macro_f1")
    ax = ordered.plot(kind="barh", x="model", y="macro_f1", legend=False, title="Macro F1 на validation-выборке")
    ax.set_xlabel("Macro F1")
    ax.set_ylabel("Модель")
    ax.figure.tight_layout()
    path = figures_dir / "experiment_comparison.png"
    ax.figure.savefig(path, dpi=160)
    plt.close(ax.figure)
    outputs.append(path)

    metrics = json.loads(Path(artifacts["metrics_path"]).read_text(encoding="utf-8"))
    matrix = metrics["test_metrics"]["confusion_matrix"]
    labels = metrics["test_metrics"]["labels"]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(matrix)
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Confusion matrix на test-выборке")
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(column, row, str(matrix[row][column]), ha="center", va="center")
    fig.tight_layout()
    path = figures_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    outputs.append(path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate result figures")
    parser.add_argument("--config", default="configs/config.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in generate_result_figures(args.config):
        print(path)


if __name__ == "__main__":
    main()
