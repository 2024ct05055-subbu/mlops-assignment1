import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

# Global variable to cache the pipeline model in memory
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = os.path.join("models", "model.joblib")
    if not os.path.exists(model_path):
        raise RuntimeError(
            f"Model artifact not found at '{model_path}'. Run training first."
        )

    # Load model once at startup
    print(f"[STARTUP] Loading model from {model_path}...")
    model = joblib.load(model_path)
    print("[STARTUP] Model loaded and cached successfully.")
    yield
    # Cleanup at shutdown if needed
    print("[SHUTDOWN] Clearing model resource.")
    model = None


app = FastAPI(
    title="Heart Disease Classifier API",
    description="Production-ready prediction API with Pydantic validation",
    version="1.0.0",
    lifespan=lifespan,
)


# Pydantic model validating all 13 features
class PatientFeatures(BaseModel):
    age: float = Field(..., ge=0, le=120, description="Age in years", examples=[63.0])
    sex: float = Field(
        ..., ge=0, le=1, description="Sex (1 = male; 0 = female)", examples=[1.0]
    )
    cp: float = Field(
        ..., ge=1, le=4, description="Chest pain type (1, 2, 3, 4)", examples=[1.0]
    )
    trestbps: float = Field(
        ...,
        ge=50,
        le=250,
        description="Resting blood pressure in mm Hg",
        examples=[145.0],
    )
    chol: float = Field(
        ..., ge=80, le=600, description="Serum cholesterol in mg/dl", examples=[233.0]
    )
    fbs: float = Field(
        ...,
        ge=0,
        le=1,
        description="Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)",
        examples=[1.0],
    )
    restecg: float = Field(
        ...,
        ge=0,
        le=2,
        description="Resting electrocardiographic results",
        examples=[2.0],
    )
    thalach: float = Field(
        ..., ge=60, le=250, description="Maximum heart rate achieved", examples=[150.0]
    )
    exang: float = Field(
        ...,
        ge=0,
        le=1,
        description="Exercise induced angina (1 = yes; 0 = no)",
        examples=[0.0],
    )
    oldpeak: float = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="ST depression induced by exercise relative to rest",
        examples=[2.3],
    )
    slope: float = Field(
        ...,
        ge=1,
        le=3,
        description="The slope of the peak exercise ST segment",
        examples=[3.0],
    )
    ca: float = Field(
        default=0.0,
        ge=0.0,
        le=3.0,
        description="Number of major vessels colored by flourosopy",
        examples=[0.0],
    )
    thal: float = Field(
        default=3.0,
        ge=3.0,
        le=7.0,
        description="Thalassemia (3 = normal; 6 = fixed defect; 7 = reversable defect)",
        examples=[6.0],
    )


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    # Liveness and readiness probe for Kubernetes
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict", status_code=status.HTTP_200_OK)
def predict(patient: PatientFeatures):
    # Access cached model
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded at startup.")

    # Convert Pydantic object directly to pandas DataFrame representing raw features
    input_df = pd.DataFrame([patient.model_dump()])

    try:
        # Generate prediction class and probability
        prediction = int(model.predict(input_df)[0])
        confidence = float(
            model.predict_proba(input_df)[0, 1]
            if prediction == 1
            else model.predict_proba(input_df)[0, 0]
        )

        return {"prediction": prediction, "confidence": round(confidence, 4)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failed: {str(e)}")
