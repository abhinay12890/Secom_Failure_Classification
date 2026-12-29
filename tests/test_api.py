from pathlib import Path

import joblib
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from main import app, config, model, required_cols

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "API is running"}


def test_model_matches_config():
    assert isinstance(model, CatBoostClassifier)
    assert required_cols == list(config["features"])
    assert len(required_cols) == 169
    assert list(model.feature_names_) == required_cols


def test_predict_missing_columns():
    response = client.post("/predict", json={"inp": {}})

    assert response.status_code == 400
    body = response.json()
    assert "detail" in body
    assert "missing_columns" in body["detail"]
    assert isinstance(body["detail"]["missing_columns"], list)
    assert len(body["detail"]["missing_columns"]) > 0


def test_predict_valid_input():
    samp = {feature: 0.0 for feature in required_cols}
    response = client.post("/predict", json={"inp": samp})

    assert response.status_code == 200
    body = response.json()

    assert body["prediction"] in {"Pass", "Fail"}
    assert isinstance(body["prob_pass"], float)
    assert isinstance(body["prob_fail"], float)

    assert 0 <= body["prob_pass"] <= 1
    assert 0 <= body["prob_fail"] <= 1
    assert abs(body["prob_pass"] + body["prob_fail"] - 1) < 1e-6
    assert body["threshold"] == config["tuned_threshold"]


def test_predict_accepts_nulls():
    samp = {feature: None for feature in required_cols}
    response = client.post("/predict", json={"inp": samp})

    assert response.status_code == 200
    assert response.json()["prediction"] in {"Pass", "Fail"}


def test_predict_ignores_extra_columns():
    samp = {feature: 0.0 for feature in required_cols}
    samp["unexpected_feature"] = 999.0
    response = client.post("/predict", json={"inp": samp})

    assert response.status_code == 200
    assert response.json()["prediction"] in {"Pass", "Fail"}


def test_sample_test_payloads_match_model_features():
    cases = joblib.load(ROOT / "sample_test.pkl")

    assert len(cases) == 10

    for case in cases:
        assert list(case.keys()) == ["inp"]
        assert list(case["inp"].keys()) == required_cols
        assert len(case["inp"]) == 169

        response = client.post("/predict", json=case)
        assert response.status_code == 200
        assert response.json()["prediction"] in {"Pass", "Fail"}
