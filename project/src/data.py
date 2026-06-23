"""Synthetic data generation, validation and leakage-safe split utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "text",
    "channel",
    "customer_tier",
    "product_area",
    "affected_users",
    "account_age_days",
    "is_production",
    "has_workaround",
]
TARGET_COLUMN = "priority"
GROUP_COLUMN = "scenario_id"
REQUIRED_COLUMNS = ["ticket_id", GROUP_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

CHANNELS = ["email", "chat", "phone", "web"]
CUSTOMER_TIERS = ["free", "standard", "premium", "enterprise"]
PRODUCT_AREAS = ["billing", "login", "payments", "performance", "security", "integrations"]
PRIORITIES = ["low", "medium", "high"]

ISSUES: list[dict[str, Any]] = [
    {"area": "billing", "name": "invoice copy is unavailable", "base": 0.4},
    {"area": "billing", "name": "incorrect tax is shown on an invoice", "base": 1.1},
    {"area": "billing", "name": "subscription renewal failed", "base": 1.7},
    {"area": "login", "name": "password reset email does not arrive", "base": 1.0},
    {"area": "login", "name": "users cannot sign in", "base": 2.0},
    {"area": "login", "name": "multi-factor authentication is unavailable", "base": 1.8},
    {"area": "payments", "name": "one card payment was declined", "base": 1.0},
    {"area": "payments", "name": "payment processing returns errors", "base": 2.2},
    {"area": "payments", "name": "duplicate charges were reported", "base": 1.8},
    {"area": "performance", "name": "a dashboard loads slowly", "base": 0.8},
    {"area": "performance", "name": "API latency is above the normal level", "base": 1.3},
    {"area": "performance", "name": "the application is unavailable", "base": 2.3},
    {"area": "security", "name": "a suspicious login was detected", "base": 2.4},
    {"area": "security", "name": "an access token may have been exposed", "base": 2.8},
    {"area": "security", "name": "permissions are broader than expected", "base": 1.7},
    {"area": "integrations", "name": "a webhook delivery is delayed", "base": 0.9},
    {"area": "integrations", "name": "CRM synchronization has stopped", "base": 1.5},
    {"area": "integrations", "name": "an export contains incomplete records", "base": 1.8},
]

IMPACTS: list[dict[str, Any]] = [
    {"name": "single_user", "phrase": "Only one user is affected", "score": 0.0, "range": (1, 2)},
    {"name": "small_team", "phrase": "A small team is affected", "score": 0.7, "range": (3, 20)},
    {"name": "many_users", "phrase": "Many users are affected", "score": 1.4, "range": (21, 500)},
    {"name": "all_users", "phrase": "The issue affects almost all users", "score": 2.1, "range": (501, 5000)},
]

OPENERS = [
    "We need help because {issue}.",
    "Support request: {issue}.",
    "The customer reports that {issue}.",
    "Please investigate: {issue}.",
    "An incident was reported: {issue}.",
    "The current problem is that {issue}.",
]

CONTEXT_SENTENCES = [
    "{impact}. The problem is {environment}.",
    "{impact}; this is happening {environment}.",
    "Scope: {impact_lower}. It occurs {environment}.",
    "The reported scope is: {impact_lower}. The affected environment is {environment}.",
]

WORKAROUND_SENTENCES = [
    "A temporary workaround is available.",
    "The team can continue using a temporary workaround.",
    "No reliable workaround is available.",
    "The issue currently blocks the normal workflow.",
]

CLOSERS = [
    "Please advise on the next step.",
    "We would appreciate an investigation.",
    "The support team needs a priority assessment.",
    "Please route this ticket to the appropriate queue.",
    "Additional logs can be provided if required.",
]


def _priority_from_score(score: float) -> str:
    if score < 2.15:
        return "low"
    if score < 4.15:
        return "medium"
    return "high"


def _make_scenario(rng: np.random.Generator, scenario_index: int) -> dict[str, Any]:
    issue = dict(rng.choice(ISSUES))
    impact = dict(rng.choice(IMPACTS))
    is_production = bool(rng.random() < 0.58)
    has_workaround = bool(rng.random() < 0.48)
    customer_tier = str(rng.choice(CUSTOMER_TIERS, p=[0.25, 0.34, 0.25, 0.16]))
    channel = str(rng.choice(CHANNELS, p=[0.34, 0.31, 0.15, 0.20]))
    affected_users = int(rng.integers(impact["range"][0], impact["range"][1] + 1))
    account_age_days = int(rng.integers(7, 2201))

    score = float(issue["base"] + impact["score"])
    score += 0.9 if is_production else 0.0
    score += 0.65 if not has_workaround else -0.15
    score += {"free": 0.0, "standard": 0.05, "premium": 0.15, "enterprise": 0.25}[customer_tier]
    score += float(rng.normal(0.0, 0.28))
    priority = _priority_from_score(score)

    return {
        "scenario_id": f"SCN-{scenario_index:04d}",
        "issue": issue["name"],
        "product_area": issue["area"],
        "impact_phrase": impact["phrase"],
        "channel": channel,
        "customer_tier": customer_tier,
        "affected_users": affected_users,
        "account_age_days": account_age_days,
        "is_production": is_production,
        "has_workaround": has_workaround,
        "priority": priority,
    }


def _render_text(rng: np.random.Generator, scenario: dict[str, Any], variant: int) -> str:
    opener = OPENERS[(variant + int(rng.integers(0, len(OPENERS)))) % len(OPENERS)]
    context = CONTEXT_SENTENCES[(variant + int(rng.integers(0, len(CONTEXT_SENTENCES)))) % len(CONTEXT_SENTENCES)]
    environment = "in production" if scenario["is_production"] else "in a non-production environment"
    if scenario["has_workaround"]:
        workaround = str(rng.choice(WORKAROUND_SENTENCES[:2]))
    else:
        workaround = str(rng.choice(WORKAROUND_SENTENCES[2:]))
    closer = CLOSERS[(variant + int(rng.integers(0, len(CLOSERS)))) % len(CLOSERS)]

    return " ".join(
        [
            opener.format(issue=scenario["issue"]),
            context.format(
                impact=scenario["impact_phrase"],
                impact_lower=scenario["impact_phrase"].lower(),
                environment=environment,
            ),
            f"Approximately {scenario['affected_users']} account(s) are involved.",
            workaround,
            closer,
        ]
    )


def generate_synthetic_tickets(
    scenarios_per_class: int = 70,
    variants_per_scenario: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate diverse synthetic tickets from latent incident scenarios.

    Labels are derived from scenario severity factors rather than selected first.
    Several paraphrases are generated per scenario so that grouped splitting can
    keep related variants in exactly one data split.
    """
    if scenarios_per_class < 10:
        raise ValueError("scenarios_per_class must be at least 10")
    if variants_per_scenario < 1:
        raise ValueError("variants_per_scenario must be positive")

    rng = np.random.default_rng(seed)
    targets = {priority: scenarios_per_class for priority in PRIORITIES}
    scenarios: list[dict[str, Any]] = []
    attempts = 0

    while any(value > 0 for value in targets.values()):
        attempts += 1
        if attempts > scenarios_per_class * 1000:
            raise RuntimeError("Could not generate a balanced scenario set")
        scenario = _make_scenario(rng, len(scenarios) + 1)
        priority = str(scenario["priority"])
        if targets[priority] <= 0:
            continue
        targets[priority] -= 1
        scenarios.append(scenario)

    records: list[dict[str, Any]] = []
    ticket_index = 1
    for scenario in scenarios:
        for variant in range(variants_per_scenario):
            records.append(
                {
                    "ticket_id": f"TCKT-{ticket_index:05d}",
                    "scenario_id": scenario["scenario_id"],
                    "text": _render_text(rng, scenario, variant),
                    "channel": scenario["channel"],
                    "customer_tier": scenario["customer_tier"],
                    "product_area": scenario["product_area"],
                    "affected_users": scenario["affected_users"],
                    "account_age_days": scenario["account_age_days"],
                    "is_production": scenario["is_production"],
                    "has_workaround": scenario["has_workaround"],
                    "priority": scenario["priority"],
                }
            )
            ticket_index += 1

    data = pd.DataFrame.from_records(records)
    return data.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def validate_dataset(data: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns")
    invalid_targets = set(data[TARGET_COLUMN].unique()) - set(PRIORITIES)
    if invalid_targets:
        raise ValueError(f"Dataset contains invalid priorities: {sorted(invalid_targets)}")
    per_group_labels = data.groupby(GROUP_COLUMN)[TARGET_COLUMN].nunique()
    if int(per_group_labels.max()) != 1:
        raise ValueError("Every scenario_id must map to one target label")


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    data = pd.read_csv(dataset_path)
    for column in ["is_production", "has_workaround"]:
        if column in data:
            data[column] = data[column].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    validate_dataset(data)
    return data


def save_dataset(data: pd.DataFrame, output: str | Path) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)


def split_by_scenario(
    data: pd.DataFrame,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create stratified train/validation/test splits without scenario overlap."""
    validate_dataset(data)
    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 0.5:
        raise ValueError("validation_size and test_size must be positive and sum to less than 0.5")

    group_labels = data[[GROUP_COLUMN, TARGET_COLUMN]].drop_duplicates()
    train_groups: list[str] = []
    validation_groups: list[str] = []
    test_groups: list[str] = []

    for priority in PRIORITIES:
        groups = group_labels.loc[group_labels[TARGET_COLUMN] == priority, GROUP_COLUMN].tolist()
        train_part, temp_part = train_test_split(
            groups,
            test_size=validation_size + test_size,
            random_state=seed,
            shuffle=True,
        )
        relative_test = test_size / (validation_size + test_size)
        validation_part, test_part = train_test_split(
            temp_part,
            test_size=relative_test,
            random_state=seed + 1,
            shuffle=True,
        )
        train_groups.extend(train_part)
        validation_groups.extend(validation_part)
        test_groups.extend(test_part)

    split_map = {
        "train": set(train_groups),
        "validation": set(validation_groups),
        "test": set(test_groups),
    }
    if split_map["train"] & split_map["validation"] or split_map["train"] & split_map["test"] or split_map["validation"] & split_map["test"]:
        raise RuntimeError("Scenario groups overlap between data splits")

    result = {
        split: data[data[GROUP_COLUMN].isin(groups)].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        for split, groups in split_map.items()
    }
    return result


def prepare_data_files(config: dict[str, Any], force: bool = False) -> dict[str, pd.DataFrame]:
    """Generate and persist the complete dataset plus leakage-safe splits."""
    paths = {name: Path(path) for name, path in config["data"]["paths"].items()}
    if not force and all(path.exists() for path in paths.values()):
        return {name: load_dataset(path) for name, path in paths.items()}

    data_cfg = config["data"]
    data = generate_synthetic_tickets(
        scenarios_per_class=int(data_cfg["scenarios_per_class"]),
        variants_per_scenario=int(data_cfg["variants_per_scenario"]),
        seed=int(config["random_state"]),
    )
    splits = split_by_scenario(
        data,
        validation_size=float(data_cfg["validation_size"]),
        test_size=float(data_cfg["test_size"]),
        seed=int(config["random_state"]),
    )
    save_dataset(data, paths["full"])
    for split_name, split_data in splits.items():
        save_dataset(split_data, paths[split_name])
    return {"full": data, **splits}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic support-ticket data and grouped splits")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    parser.add_argument("--force", action="store_true", help="Overwrite existing data files")
    return parser.parse_args()


def main() -> None:
    from src.config import load_config

    args = parse_args()
    config = load_config(args.config)
    datasets = prepare_data_files(config, force=args.force)
    for name, frame in datasets.items():
        print(f"{name}: rows={len(frame)}, scenarios={frame[GROUP_COLUMN].nunique()}, distribution={frame[TARGET_COLUMN].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
