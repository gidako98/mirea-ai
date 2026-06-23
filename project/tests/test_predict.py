import pytest

from src.data import generate_synthetic_tickets
from src.modeling import build_full_logistic_model, predict_records, split_features_target


def _trained_model():
    data = generate_synthetic_tickets(scenarios_per_class=15, variants_per_scenario=2, seed=10)
    x, y = split_features_target(data)
    model = build_full_logistic_model(max_text_features=1500, c_value=1.0, max_iter=500)
    model.fit(x, y)
    return model


def test_predict_records_returns_probabilities_and_confidence():
    model = _trained_model()
    record = {
        "text": "A production security incident affects many users and there is no reliable workaround.",
        "channel": "email",
        "customer_tier": "enterprise",
        "product_area": "security",
        "affected_users": 850,
        "account_age_days": 800,
        "is_production": True,
        "has_workaround": False,
    }
    result = predict_records(model, [record])

    assert len(result) == 1
    assert result[0]["priority"] in {"low", "medium", "high"}
    assert set(result[0]["probabilities"]) == {"low", "medium", "high"}
    assert 0.0 <= result[0]["confidence"] <= 1.0


def test_predict_records_rejects_missing_fields():
    model = _trained_model()
    with pytest.raises(ValueError, match="Missing input fields"):
        predict_records(model, [{"text": "A valid-looking but incomplete ticket text."}])
