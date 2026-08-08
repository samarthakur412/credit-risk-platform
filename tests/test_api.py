"""
Integration tests for the FastAPI service, using FastAPI's TestClient
(which runs the app in-process, including the lifespan/model-loading hook —
no network calls or running server required).
"""
import pytest
from fastapi.testclient import TestClient

from api.main import app

GOOD_APPLICANT = {
    "age": 34, "employment_type": "Salaried", "employment_length_years": 6.5,
    "monthly_income": 65000, "home_ownership": "Owned", "residence_years": 5.0,
    "num_dependents": 1, "credit_history_length_years": 9.0, "num_open_accounts": 4,
    "num_credit_inquiries_6m": 0, "delinquencies_2yrs": 0, "public_records": 0,
    "bankruptcy_flag": 0, "credit_utilization_pct": 18.0, "savings_balance": 250000,
    "loan_purpose": "Home Improvement", "loan_amount": 250000, "loan_term_months": 36,
    "interest_rate_pct": 11.5, "existing_monthly_debt": 3000,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan startup (loads the model)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert "best_model" in body
    assert body["n_test"] > 0


def test_predict_good_applicant(client):
    r = client.post("/predict", json=GOOD_APPLICANT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert 300 <= body["credit_score"] <= 900
    assert body["decision"] in {"Approve", "Review", "Reject"}
    assert len(body["top_risk_factors"]) == 5


def test_predict_rejects_invalid_income(client):
    bad = {**GOOD_APPLICANT, "monthly_income": -1000}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422  # Pydantic validation error


def test_predict_rejects_unknown_field(client):
    bad = {**GOOD_APPLICANT, "gender": "F"}  # extra="forbid" in schema
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_invalid_category(client):
    bad = {**GOOD_APPLICANT, "loan_purpose": "Not A Real Purpose"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_batch_predict(client):
    r = client.post("/predict/batch", json={"applicants": [GOOD_APPLICANT, GOOD_APPLICANT]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert len(body["results"]) == 2


def test_bankruptcy_forces_overlay(client):
    risky = {**GOOD_APPLICANT, "bankruptcy_flag": 1}
    r = client.post("/predict", json=risky)
    body = r.json()
    assert body["hard_overlay_triggered"] is True
    assert body["decision"] != "Approve"
