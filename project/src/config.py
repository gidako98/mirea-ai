"""Configuration loading and validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path("configs/config.json")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the project JSON configuration and validate required sections."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config: dict[str, Any] = json.load(file)

    required_sections = {"project_name", "random_state", "data", "artifacts", "model", "service"}
    missing = required_sections - set(config)
    if missing:
        raise ValueError(f"Config is missing required sections: {sorted(missing)}")
    return config
