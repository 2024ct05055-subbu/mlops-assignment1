import os
import random
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def train_and_package():
    seed_everything(42)

    # Ensure output directories exist
    os.makedirs("models", exist_ok=True)

    # Set MLflow experiment
    mlflow.set_experiment("heart-disease")

    # Load cleaned dataset
    df = pd.read_csv("data/processed/heart_clean.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    categorical_cols = ["cp", "restecg", "slope", "thal", "sex", "fbs", "exang"]

    # Create preprocessor pipeline
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    # Pack full pipeline: preprocessing + estimator
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=1.0, penalty="l2", solver="liblinear", random_state=42
                ),
            ),
        ]
    )

    print("[INFO] Training full pipeline and logging to MLflow...")

    with mlflow.start_run(run_name="Final_Unified_Pipeline"):
        # Track hyperparameters
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", 1.0)
        mlflow.log_param("penalty", "l2")
        mlflow.log_param("solver", "liblinear")
        mlflow.log_param("random_state", 42)

        # Track cross-validation metrics on training
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        metrics = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }
        cv_results = cross_validate(full_pipeline, X, y, cv=cv, scoring=metrics)

        # Log cross-validated metrics
        for name in metrics.keys():
            mlflow.log_metric(f"mean_{name}", float(cv_results[f"test_{name}"].mean()))

        # Fit pipeline on the entire dataset
        full_pipeline.fit(X, y)

        # Local export to joblib for Docker
        joblib.dump(full_pipeline, "models/model.joblib")
        print("[INFO] Successfully exported full pipeline to models/model.joblib")

        # Log Pipeline Model to MLflow with signature
        signature = infer_signature(X, full_pipeline.predict(X))
        mlflow.sklearn.log_model(
            sk_model=full_pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X.iloc[[0]],
            serialization_format="cloudpickle",
        )
        print("[INFO] Successfully logged pipeline model to MLflow.")


if __name__ == "__main__":
    train_and_package()
