import os
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

MODEL_PATH = os.getenv('MODEL_PATH','artifacts/model.joblib')
REQUESTS = Counter('prediction_requests_total','Prediction requests', ['outcome'])
LATENCY = Histogram('prediction_latency_seconds','Prediction latency')
model = None

@asynccontextmanager
async def lifespan(app):
    global model
    model = joblib.load(MODEL_PATH) if Path(MODEL_PATH).exists() else None
    yield

app = FastAPI(title='Heart Disease MLOps Demo',version='1.0.0',lifespan=lifespan)
class Patient(BaseModel):
    age: float = Field(ge=0,le=120)
    sex: int = Field(ge=0,le=1)
    cp: int = Field(ge=1,le=4)
    trestbps: float = Field(gt=0,le=300)
    chol: float = Field(ge=0,le=1000)
    fbs: int = Field(ge=0,le=1)
    restecg: int = Field(ge=0,le=2)
    thalach: float = Field(gt=0,le=250)
    exang: int = Field(ge=0,le=1)
    oldpeak: float = Field(ge=0,le=10)
    slope: int = Field(ge=1,le=3)
    ca: int = Field(ge=0,le=3)
    thal: int = Field(ge=3,le=7)

@app.get('/health')
def health():
    return {'status':'ok' if model is not None else 'model_unavailable'}

@app.get('/metrics')
def metrics():
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)

@app.post('/predict')
def predict(patient:Patient):
    if model is None:
        REQUESTS.labels('unavailable').inc()
        raise HTTPException(status_code=503,detail='Model artifact unavailable; train the model first')
    with LATENCY.time():
        try:
            data = pd.DataFrame([patient.model_dump()])
            probability = float(model.predict_proba(data)[0,1])
            REQUESTS.labels('success').inc()
            return {'prediction':int(probability>=0.5),'probability':round(probability,6),'disclaimer':'Educational demonstration; not for clinical use'}
        except Exception:
            REQUESTS.labels('error').inc()
            raise HTTPException(status_code=500,detail='Prediction failed')
