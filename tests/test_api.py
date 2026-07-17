from fastapi.testclient import TestClient
from main import app,model

client=TestClient(app)

def test_root_endpoint():
    response=client.get("/")

    assert response.status_code==200
    assert response.json()=={"message":"API is running"}

def test_predict_missing_columns():
    response=client.post("/predict",json={"inp":{}})

    assert response.status_code==400
    body=response.json()
    assert "detail" in body
    assert "missing_columns" in body["detail"]
    assert isinstance(body["detail"]["missing_columns"], list)
    assert len(body["detail"]["missing_columns"]) > 0

def test_predict_valid_input():
    samp={feature:0.0 for feature in model.feature_names_in_}
    response=client.post("/predict",json={"inp":samp})
    
    assert response.status_code==200
    body=response.json()

    assert body["prediction"] in {"Pass","Fail"}
    assert isinstance(body["prob_pass"],float)
    assert isinstance(body["prob_fail"],float)

    assert 0<=body["prob_pass"]<=1
    assert 0<=body["prob_fail"]<=1
    assert abs(body["prob_pass"] + body["prob_fail"] - 1) < 1e-6