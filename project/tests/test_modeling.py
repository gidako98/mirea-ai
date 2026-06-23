from src.data import generate_synthetic_tickets, split_by_scenario
from src.modeling import build_dummy_model, build_full_logistic_model, evaluate_model, split_features_target


def test_full_model_beats_majority_baseline_on_unseen_scenarios():
    data = generate_synthetic_tickets(scenarios_per_class=30, variants_per_scenario=3, seed=21)
    splits = split_by_scenario(data, validation_size=0.15, test_size=0.15, seed=21)
    x_train, y_train = split_features_target(splits["train"])
    x_test, y_test = split_features_target(splits["test"])

    baseline = build_dummy_model()
    baseline.fit(x_train, y_train)
    baseline_metrics = evaluate_model(baseline, x_test, y_test)

    model = build_full_logistic_model(max_text_features=2500, c_value=1.5, max_iter=700)
    model.fit(x_train, y_train)
    final_metrics = evaluate_model(model, x_test, y_test)

    assert final_metrics["macro_f1"] > baseline_metrics["macro_f1"]
    assert final_metrics["macro_f1"] >= 0.60
