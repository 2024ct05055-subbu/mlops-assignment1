import os
import pandas as pd
import joblib


def predict_raw(raw_data_df, model_path="models/model.joblib"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run training first."
        )
    pipeline = joblib.load(model_path)
    predictions = pipeline.predict(raw_data_df)
    probabilities = pipeline.predict_proba(raw_data_df)[:, 1]
    return predictions, probabilities


if __name__ == "__main__":
    sample_raw = pd.DataFrame(
        [
            {
                "age": 63,
                "sex": 1,
                "cp": 1,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 3,
                "ca": 0.0,
                "thal": 6.0,
            }
        ]
    )
    preds, probs = predict_raw(sample_raw)
    print(f"Prediction: {preds[0]}, Probability: {probs[0]:.4f}")
