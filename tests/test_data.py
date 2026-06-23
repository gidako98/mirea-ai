from src.data import GROUP_COLUMN, REQUIRED_COLUMNS, generate_synthetic_tickets, split_by_scenario


def test_generated_data_is_diverse_and_valid():
    data = generate_synthetic_tickets(scenarios_per_class=15, variants_per_scenario=3, seed=7)

    assert set(REQUIRED_COLUMNS).issubset(data.columns)
    assert len(data) == 15 * 3 * 3
    assert set(data["priority"].unique()) == {"low", "medium", "high"}
    assert data["text"].str.len().min() > 20
    assert data["text"].nunique() / len(data) > 0.95
    assert data.groupby(GROUP_COLUMN)["priority"].nunique().max() == 1


def test_grouped_split_has_no_scenario_leakage():
    data = generate_synthetic_tickets(scenarios_per_class=20, variants_per_scenario=2, seed=42)
    splits = split_by_scenario(data, validation_size=0.15, test_size=0.15, seed=42)

    train = set(splits["train"][GROUP_COLUMN])
    validation = set(splits["validation"][GROUP_COLUMN])
    test = set(splits["test"][GROUP_COLUMN])

    assert not train & validation
    assert not train & test
    assert not validation & test
    for split in splits.values():
        assert set(split["priority"].unique()) == {"low", "medium", "high"}
