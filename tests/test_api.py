"""Tests for the FastAPI service.

We use FastAPI's TestClient, which runs the app in-process (no server needed).
Using it as a context manager (`with TestClient(app) as client`) triggers the
startup/shutdown "lifespan", so the model is loaded exactly as in production.
"""

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.api.main import app
from churn.config import settings
from churn.data import generate_dataset, split_dataset
from churn.model import build_model


@pytest.fixture(scope="module", autouse=True)
def trained_model_on_disk():
    """Make sure a trained model exists where the API expects to load it."""
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_samples=1500, random_state=0)
    X_train, _, y_train, _ = split_dataset(df)
    model = build_model().fit(X_train, y_train)
    joblib.dump(model, settings.model_path)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_returns_valid_probability(client):
    payload = {
        "tenure_months": 2,
        "monthly_charges": 99.9,
        "total_charges": 199.8,
        "num_support_tickets": 5,
        "age": 70,
        "contract_type": "month_to_month",
        "payment_method": "electronic_check",
        "has_internet": "yes",
        "is_senior": "yes",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)


def test_predict_rejects_invalid_input(client):
    # contract_type is not one of the allowed values -> 422 before the model.
    bad = {
        "tenure_months": 2,
        "monthly_charges": 99.9,
        "total_charges": 199.8,
        "num_support_tickets": 5,
        "age": 70,
        "contract_type": "lifetime",  # invalid
        "payment_method": "electronic_check",
        "has_internet": "yes",
        "is_senior": "yes",
    }
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_metrics_endpoint_exposes_prometheus(client):
    client.post(
        "/predict",
        json={
            "tenure_months": 40,
            "monthly_charges": 30.0,
            "total_charges": 1200.0,
            "num_support_tickets": 0,
            "age": 35,
            "contract_type": "two_year",
            "payment_method": "card",
            "has_internet": "no",
            "is_senior": "no",
        },
    )
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "churn_predictions_total" in response.text
