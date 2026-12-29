import json
from typing import Dict, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


with open("cat_config.json", "r") as f:
    config = json.load(f)

threshold = float(config["tuned_threshold"])
model = joblib.load("best_cat_model.pkl")
required_cols = list(config["features"])
model_features = list(model.feature_names_)

if model_features != required_cols:
    raise ValueError("cat_config.json features do not match best_cat_model.pkl")

app = FastAPI()


class InputData(BaseModel):
    inp: Dict[str, Optional[float]]


@app.get("/")
def welcome():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: InputData):
    missing = [col for col in required_cols if col not in data.inp]
    if missing:
        raise HTTPException(status_code=400, detail={"missing_columns": missing})

    # Keep only model features, in the order the model was fitted with.
    # JSON null is converted back to NaN; CatBoost handles missing values natively.
    row = {
        col: float("nan") if data.inp[col] is None else data.inp[col]
        for col in required_cols
    }
    model_input = pd.DataFrame([row], columns=required_cols)
    pred = model.predict_proba(model_input)[0][1]
    prediction = "Fail" if pred >= threshold else "Pass"
    return {
        "prediction": prediction,
        "prob_pass": float(1 - pred),
        "prob_fail": float(pred),
        "threshold": threshold,
    }
