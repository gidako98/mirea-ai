"""Generate reproducible EDA summaries and report-ready figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data import GROUP_COLUMN, TARGET_COLUMN, load_dataset


def generate_eda_artifacts(config_path: str | Path = "configs/config.json") -> dict[str, Any]:
    config = load_config(config_path)
    data = load_dataset(config["data"]["paths"]["full"])
    figures_dir = Path(config["artifacts"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "rows": int(len(data)),
        "scenarios": int(data[GROUP_COLUMN].nunique()),
        "missing_values": {key: int(value) for key, value in data.isna().sum().to_dict().items()},
        "duplicate_texts": int(data["text"].duplicated().sum()),
        "unique_texts": int(data["text"].nunique()),
        "target_distribution": {key: int(value) for key, value in data[TARGET_COLUMN].value_counts().to_dict().items()},
        "text_length_words": {
            "mean": round(float(data["text"].str.split().str.len().mean()), 2),
            "median": round(float(data["text"].str.split().str.len().median()), 2),
            "min": int(data["text"].str.split().str.len().min()),
            "max": int(data["text"].str.split().str.len().max()),
        },
    }

    summary_path = Path(config["artifacts"]["eda_summary_path"])
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    target_counts = data[TARGET_COLUMN].value_counts().reindex(["low", "medium", "high"])
    ax = target_counts.plot(kind="bar", title="Распределение целевой переменной")
    ax.set_xlabel("Приоритет")
    ax.set_ylabel("Количество обращений")
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / "target_distribution.png", dpi=160)
    plt.close(ax.figure)

    lengths = data["text"].str.split().str.len()
    ax = lengths.plot(kind="hist", bins=18, title="Распределение длины текста")
    ax.set_xlabel("Количество слов")
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / "text_length_distribution.png", dpi=160)
    plt.close(ax.figure)

    channel_table = pd.crosstab(data["channel"], data[TARGET_COLUMN], normalize="index")
    channel_table = channel_table.reindex(columns=["low", "medium", "high"])
    ax = channel_table.plot(kind="bar", stacked=True, title="Доли приоритетов по каналам")
    ax.set_xlabel("Канал")
    ax.set_ylabel("Доля")
    ax.legend(title="Приоритет")
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / "priority_by_channel.png", dpi=160)
    plt.close(ax.figure)

    environment_table = pd.crosstab(data["is_production"], data[TARGET_COLUMN], normalize="index")
    environment_table = environment_table.reindex(columns=["low", "medium", "high"])
    ax = environment_table.plot(kind="bar", stacked=True, title="Приоритет и production-контекст")
    ax.set_xlabel("Production")
    ax.set_ylabel("Доля")
    ax.legend(title="Приоритет")
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / "priority_by_environment.png", dpi=160)
    plt.close(ax.figure)

    return summary


def generate_architecture_figure(config_path: str | Path = "configs/config.json") -> Path:
    config = load_config(config_path)
    output = Path(config["artifacts"]["figures_dir"]) / "pipeline_architecture.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    labels = [
        "Синтетические\nсценарии",
        "Grouped split\ntrain/val/test",
        "Эксперименты\nи выбор модели",
        "model.joblib\nmetadata.json",
        "FastAPI\n/health /predict /metrics",
    ]
    x_positions = [0.02, 0.22, 0.43, 0.64, 0.82]
    widths = [0.14, 0.15, 0.16, 0.15, 0.16]
    for index, (x, width, label) in enumerate(zip(x_positions, widths, labels)):
        rectangle = plt.Rectangle((x, 0.35), width, 0.3, fill=False, linewidth=1.5)
        ax.add_patch(rectangle)
        ax.text(x + width / 2, 0.5, label, ha="center", va="center", fontsize=10)
        if index < len(labels) - 1:
            next_x = x_positions[index + 1]
            ax.annotate("", xy=(next_x, 0.5), xytext=(x + width, 0.5), arrowprops={"arrowstyle": "->"})
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate EDA summaries and figures")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_eda_artifacts(args.config)
    generate_architecture_figure(args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
