from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

# --- Instantiate target FastAPI app inside test context ---
app = FastAPI()


class PatientData(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float = Field(default=0.0)
    thal: float = Field(default=3.0)


# Endpoint
@app.post("/predict")
def predict_endpoint(data: PatientData):
    model_path = "models/model.joblib"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=500, detail="Model artifact missing.")

    # Load and score
    pipeline = joblib.load(model_path)
    input_df = pd.DataFrame([data.model_dump()])

    pred = int(pipeline.predict(input_df)[0])
    prob = float(pipeline.predict_proba(input_df)[0, 1])

    return {"prediction": pred, "probability": prob}


client = TestClient(app)


def test_api_valid_input():
    # Test API with perfectly matching, valid data payload.
    payload = {
        "age": 63.0,
        "sex": 1.0,
        "cp": 1.0,
        "trestbps": 145.0,
        "chol": 233.0,
        "fbs": 1.0,
        "restecg": 2.0,
        "thalach": 150.0,
        "exang": 0.0,
        "oldpeak": 2.3,
        "slope": 3.0,
        "ca": 0.0,
        "thal": 6.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    assert "prediction" in json_data
    assert json_data["prediction"] in [0, 1]
    assert 0.0 <= json_data["probability"] <= 1.0


def test_api_missing_fields_defaults():
    # Test API with missing non-required fields that fallback to defaults.
    # Payload omitting 'ca' and 'thal'
    payload = {
        "age": 63.0,
        "sex": 1.0,
        "cp": 1.0,
        "trestbps": 145.0,
        "chol": 233.0,
        "fbs": 1.0,
        "restecg": 2.0,
        "thalach": 150.0,
        "exang": 0.0,
        "oldpeak": 2.3,
        "slope": 3.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_api_bad_datatype():
    # Test API validation error when data structures contain bad types.
    payload = {
        "age": "sixty-three",  # String passed instead of float
        "sex": 1.0,
        "cp": 1.0,
        "trestbps": 145.0,
        "chol": 233.0,
        "fbs": 1.0,
        "restecg": 2.0,
        "thalach": 150.0,
        "exang": 0.0,
        "oldpeak": 2.3,
        "slope": 3.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Unprocessable Entity
