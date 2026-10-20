import os
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline

# Import the data loader function directly
from src.data_loader import load_and_save_raw
from src.predict import predict_raw


def test_data_loader():
    # Test that the raw data loader returns expected columns and shape.
    df = load_and_save_raw()
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] > 0
    assert "age" in df.columns
    assert "num" in df.columns


def test_data_cleaning():
    # Test that cleaning eliminates NaNs and yields a binary target.
    # Read the cleaned output generated during EDA
    assert os.path.exists("data/processed/heart_clean.csv")
    df_clean = pd.read_csv("data/processed/heart_clean.csv")

    # No missing values should remain in crucial columns
    assert df_clean["ca"].isna().sum() == 0
    assert df_clean["thal"].isna().sum() == 0

    # The target should be strictly binary (0 or 1)
    assert "target" in df_clean.columns
    assert set(df_clean["target"].unique()).issubset({0, 1})


def test_preprocessor_and_model_training():
    # Test that preprocessor outputs correct shapes and model beats sanity threshold.
    # Load full packaged pipeline
    assert os.path.exists("models/model.joblib")
    pipeline = joblib.load("models/model.joblib")

    # Verify components
    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps

    # Extract training data
    df = pd.read_csv("data/processed/heart_clean.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    # Verify preprocessor output
    preprocessed_X = pipeline.named_steps["preprocessor"].transform(X)
    assert not np.isnan(preprocessed_X).any()
    assert preprocessed_X.shape[0] == X.shape[0]

    # Evaluate sanity threshold
    predictions = pipeline.predict(X)
    accuracy = np.mean(predictions == y)
    assert accuracy > 0.70, (
        f"Sanity accuracy checks failed! Expected >0.70, got {accuracy:.4f}"
    )


def test_prediction_output():
    # Verify inference returns a binary label and valid probability metrics.
    sample_raw = pd.DataFrame(
        [
            {
                "age": 55,
                "sex": 1,
                "cp": 2,
                "trestbps": 130,
                "chol": 250,
                "fbs": 0,
                "restecg": 1,
                "thalach": 160,
                "exang": 0,
                "oldpeak": 1.2,
                "slope": 2,
                "ca": 0.0,
                "thal": 3.0,
            }
        ]
    )

    preds, probs = predict_raw(sample_raw)
    assert len(preds) == 1
    assert preds[0] in [0, 1]
    assert 0.0 <= probs[0] <= 1.0
