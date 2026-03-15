import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

@pytest.fixture(scope="module")
def client():

    from api.main import app
    with TestClient(app) as c:
        yield c

def _valid_transaction():
    return {
        "card_id": "test-card-001",
        "amount": 250.00,
        "merchant_id": "merch-test-001",
        "merchant_category": "grocery",
        "merchant_lat": 40.7128,
        "merchant_lon": -74.0060,
    }

class TestPredictEndpoint:

    def test_predict_valid_transaction(self, client):
        resp = client.post("/predict", json=_valid_transaction())
        assert resp.status_code == 200
        data = resp.json()
        assert "fraud_probability" in data
        assert "is_fraud" in data
        assert "risk_level" in data
        assert "transaction_id" in data
        assert 0 <= data["fraud_probability"] <= 1

    def test_predict_returns_explanation(self, client):
        resp = client.post("/predict", json=_valid_transaction())
        data = resp.json()
        assert "explanation" in data

    def test_predict_invalid_amount(self, client):
        tx = _valid_transaction()
        tx["amount"] = -100
        resp = client.post("/predict", json=tx)
        assert resp.status_code == 422

    def test_predict_invalid_category(self, client):
        tx = _valid_transaction()
        tx["merchant_category"] = "nonexistent_category"
        resp = client.post("/predict", json=tx)
        assert resp.status_code == 422

    def test_predict_missing_fields(self, client):
        resp = client.post("/predict", json={"amount": 100.0})
        assert resp.status_code == 422

    def test_predict_high_amount_transaction(self, client):
        tx = _valid_transaction()
        tx["amount"] = 50000.0
        tx["merchant_category"] = "jewelry"
        resp = client.post("/predict", json=tx)
        assert resp.status_code == 200
        data = resp.json()
        assert data["fraud_probability"] >= 0

class TestFeedbackEndpoint:

    def test_submit_feedback(self, client):
        resp = client.post("/predict", json=_valid_transaction())
        tx_id = resp.json()["transaction_id"]
        resp = client.post("/feedback", json={
            "transaction_id": tx_id,
            "actual_label": 0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"

    def test_feedback_fraud_label(self, client):
        resp = client.post("/predict", json=_valid_transaction())
        tx_id = resp.json()["transaction_id"]

        resp = client.post("/feedback", json={
            "transaction_id": tx_id,
            "actual_label": 1,
        })
        assert resp.status_code == 200

    def test_feedback_invalid_label(self, client):
        resp = client.post("/feedback", json={
            "transaction_id": "some-tx-id",
            "actual_label": 5,
        })
        assert resp.status_code == 422

class TestHealthEndpoint:

    def test_health_check(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "database_stats" in data

class TestMetricsEndpoint:

    def test_metrics(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_predictions" in data
        assert "total_feedback" in data

class TestDriftEndpoint:

    def test_drift_report(self, client):
        resp = client.get("/drift-report")
        assert resp.status_code in [200, 503]
