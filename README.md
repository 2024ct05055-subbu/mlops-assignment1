# End-to-End MLOps: Heart Disease Classification

## Objective and limitations
Build a reproducible binary classifier from the **UCI Cleveland Heart Disease** dataset, track experiments, expose a REST prediction API, containerize the service, run CI checks, deploy to Google Cloud Run, and monitor operational metrics. **This is an educational prototype, not a clinical device or a validated future-risk predictor.** Do not send real patient data to the public demonstration endpoint.

## 1. Architecture
`UCI CSV -> schema validation -> train/test split -> preprocessing pipeline -> 5-fold CV + grid search -> MLflow -> serialized model -> FastAPI -> Docker -> Cloud Run -> metrics/logs`

The source file contains **13 predictors plus 1 diagnosis field**, not 14 predictors. Its original target has values 0–4; this project maps `0 -> no recorded disease`, `1–4 -> recorded disease`. Cleveland contains a small cohort, so expect unstable estimates and limited generalizability.

## 2. Project structure
```text
heart_mlops/
  README.md
  Heart_Disease_MLOps.ipynb
  requirements.txt
  pipeline.py
  app.py
  sample_patient.json
  Dockerfile
  .dockerignore
  .gitignore
  tests/test_pipeline.py
  tests/test_api.py
  .github/workflows/ci.yml
  artifacts/                 # created by training
```

## 3. Setup
Requires Python 3.11, Docker, and internet access to fetch the public dataset.
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
For fully offline training, download `processed.cleveland.data` from the UCI URL in `pipeline.py` and run `DATA_PATH=path/to/processed.cleveland.data python pipeline.py` (PowerShell: `$env:DATA_PATH='path/to/processed.cleveland.data'; python pipeline.py`). Do not commit sensitive datasets.

## 4. Data understanding and preprocessing
Columns: `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`. The Cleveland file uses `?` for missing values. Convert numeric columns, remove rows missing target, drop exact duplicate rows, and binarize target. Use an 80/20 **stratified** holdout split (seed 42). **Fit all imputation, one-hot encoding, and scaling only on training folds** via scikit-learn `Pipeline` and `ColumnTransformer`, preventing leakage. Numeric: median imputation + standardization; categorical: mode imputation + one-hot encoding with unknown categories ignored.

## 5. EDA and training notebook
```bash
jupyter notebook Heart_Disease_MLOps.ipynb
```
Execute notebook cells in order to inspect missingness, label distribution, correlations, cross-validation, holdout evaluation, and MLflow runs. The notebook uses the same `pipeline.py` as the production training entry point.

## 6. Training and experiment tracking
In one terminal:
```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
In another:
```bash
python pipeline.py
```
View runs at `http://127.0.0.1:5000`. Logistic Regression and Random Forest are tuned with stratified 5-fold CV, selecting by mean CV ROC-AUC. The untouched holdout is evaluated **once**, after selection, for accuracy, F1, and ROC-AUC. Results are dataset- and version-dependent: do not invent scores. MLflow logs CV scores, parameters, final holdout metrics, and a serialized model artifact. For shared production tracking, use a persistent remote tracking store and object storage; local `mlruns` is for learning.

## 7. Automated tests
```bash
pytest -q
```
The provided tests validate schema, preprocessing, health endpoint, and input validation. Add integration, fairness, security, load, and data-quality tests before production use.

## 8. Run the prediction API
```bash
uvicorn app:app --reload --port 8000
```
Open `http://127.0.0.1:8000/docs` for Swagger UI. Try:
```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data-binary @sample_patient.json
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
```
`prediction=1` means estimated dataset-positive class at a **demonstration threshold of 0.5**, not a diagnosis. The API does not persist request bodies. Avoid sending identifiable health data to logs.

## 9. Containerize
**Train first** so `artifacts/model.joblib` exists.
```bash
python pipeline.py
docker build -t heart-disease-api:local .
docker run --rm -p 8080:8080 heart-disease-api:local
curl http://localhost:8080/health
```
The model is baked into the image, making the deployment artifact immutable. For real releases, pin dependency versions, record a model version/hash, and use image digests.

## 10. CI/CD workflow
`.github/workflows/ci.yml` runs on pushes and pull requests: installs dependencies, runs pytest, trains the demo model, and builds the Docker image. The example **does not automatically deploy**. For production CD, separate model training from image promotion, require evaluation gates and human approval, and deploy only reviewed images from a trusted registry. UCI availability can affect CI; mirror the public demo dataset with license/provenance checks for reliable builds.

## 11. Deploy to Google Cloud Run (manual, optional)
Prerequisites: Google Cloud project, billing enabled, `gcloud` authenticated, Cloud Run / Cloud Build / Artifact Registry APIs enabled, and IAM permissions. Replace placeholders:
```bash
export PROJECT_ID=YOUR_PROJECT_ID
export REGION=us-central1
export REPO=heart-mlops
export IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/heart-api:v1
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create $REPO --repository-format=docker --location=$REGION
gcloud auth configure-docker $REGION-docker.pkg.dev
docker build -t $IMAGE .
docker push $IMAGE
gcloud run deploy heart-api --image $IMAGE --region $REGION --no-allow-unauthenticated
```
For an authenticated service, use identity-token authentication when invoking the Cloud Run URL. Keep access restricted; do not make health predictions publicly accessible. Cloud Run authentication, budgets, registry storage, and observability can incur charges. Commands are illustrative and have not been executed against your cloud account.

## 12. Monitoring and operations
`GET /metrics` exports `prediction_requests_total{outcome=...}` and `prediction_latency_seconds` for a Prometheus-compatible scraper. Cloud Run does **not** automatically scrape this endpoint; configure a compatible managed collector or an external monitoring system, and secure the endpoint. Use Cloud Monitoring for platform metrics such as error rate, request count, latency, and CPU/memory. Set alerts for elevated 5xx rate, p95 latency, and unavailable model. Add privacy-safe aggregate feature drift, missingness, class mix, and (when delayed verified labels exist) performance monitoring. Re-training must be gated by independent evaluation and clinical governance.

## 13. Reproducibility and responsible use
Use fixed random seeds, training-only transforms, explicit dataset provenance, a requirements lockfile, versioned model artifacts, and CI tests. The current demo has no external clinical validation, calibration study, subgroup audit, prospective evaluation, authentication layer beyond Cloud Run IAM, or medical regulatory approval. Missing values and historical sampling may bias outputs. **Do not use for medical decisions.**

## 14. Assignment evidence checklist
Capture screenshots of notebook EDA, MLflow runs/metrics, pytest passing, Docker build, Swagger `/docs`, example prediction, CI workflow green, deployed Cloud Run revision, and monitoring graphs. Report your actual metrics and any failures rather than fabricated numbers.

## 15. Suggested future improvements
Add `pandera`/Great Expectations checks, model registry and approval stages, pinned dependency hashes, drift dashboards, input distribution monitoring, canary deployment, rollback, secrets management, rate limiting, data retention policy, fairness/calibration evaluation, and a larger representative dataset.
