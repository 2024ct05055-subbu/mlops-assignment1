import os
from pathlib import Path
import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]
FEATURES = COLUMNS[:-1]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC = [x for x in FEATURES if x not in CATEGORICAL]
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)


def load_data(path=None):
    df = pd.read_csv(path or DATA_URL, header=None, names=COLUMNS, na_values=["?"])
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["target"]).drop_duplicates().reset_index(drop=True)
    df["target"] = (df["target"] > 0).astype(int)
    return df


def make_preprocessor():
    num = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", num, NUMERIC), ("categorical", cat, CATEGORICAL)]
    )


def train(data_path=None, artifact_path="artifacts/model.joblib", tracking_uri=None):
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {"model__C": [0.1, 1, 10]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {"model__n_estimators": [100, 200], "model__max_depth": [3, 6, None]},
        ),
    }
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("heart-disease-classification")
    best_name, best_search, best_cv = None, None, -1
    for name, (estimator, grid) in candidates.items():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(
                Pipeline([("preprocess", make_preprocessor()), ("model", estimator)]),
                grid,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            mlflow.log_params({"algorithm": name, **search.best_params_})
            mlflow.log_metric("cv_roc_auc", float(search.best_score_))
            if search.best_score_ > best_cv:
                best_name, best_search, best_cv = name, search, search.best_score_
    model = best_search.best_estimator_
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "cv_roc_auc": float(best_cv),
    }
    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_path)
    with mlflow.start_run(run_name="selected_model_holdout"):
        mlflow.log_params(
            {
                "selected_algorithm": best_name,
                "holdout_fraction": 0.2,
                "random_state": 42,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(artifact_path)
    print("Selected:", best_name, "Metrics:", metrics)
    print(classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    return model, metrics


if __name__ == "__main__":
    train(
        data_path=os.getenv("DATA_PATH"), tracking_uri=os.getenv("MLFLOW_TRACKING_URI")
    )
