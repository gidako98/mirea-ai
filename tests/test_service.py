import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from src.data import generate_synthetic_tickets
from src.modeling import build_full_logistic_model, split_features_target
from src.service import create_app


def _test_app(tmp_path: Path):
    data = generate_synthetic_tickets(scenarios_per_class=12, variants_per_scenario=2, seed=11)
    x, y = split_features_target(data)
    model = build_full_logistic_model(max_text_features=1200, c_value=1.0, max_iter=500)
    model.fit(x, y)

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    model_path = artifacts / "model.joblib"
    metadata_path = artifacts / "model_metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps({"model_version": "test-model-v1"}), encoding="utf-8")

    config = {
        "project_name": "ticket-priority-triage-test",
        "random_state": 42,
        "data": {"paths": {}},
        "artifacts": {
            "model_path": str(model_path),
            "metadata_path": str(metadata_path),
            "metrics_path": str(artifacts / "metrics.json"),
            "experiments_path": str(artifacts / "experiments.csv"),
            "eda_summary_path": str(artifacts / "eda.json"),
            "figures_dir": str(artifacts / "figures"),
        },
        "model": {},
        "service": {"host": "127.0.0.1", "port": 8000},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return create_app(config_path)


def test_http_endpoints_and_validation(tmp_path):
    app = _test_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["model_version"] == "test-model-v1"

        payload = {
            "items": [
                {
                    "text": "Payment processing returns errors in production for many users and no workaround exists.",
                    "channel": "phone",
                    "customer_tier": "enterprise",
                    "product_area": "payments",
                    "affected_users": 1000,
                    "account_age_days": 600,
                    "is_production": True,
                    "has_workaround": False,
                }
            ]
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 1
        assert body["model_version"] == "test-model-v1"
        assert body["predictions"][0]["priority"] in {"low", "medium", "high"}

        invalid = client.post("/predict", json={"items": [{"text": "too short"}]})
        assert invalid.status_code == 422

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["requests_total"] >= 3
        assert metrics.json()["predictions_total"] == 1

        docs = client.get("/docs")
        assert docs.status_code == 200
