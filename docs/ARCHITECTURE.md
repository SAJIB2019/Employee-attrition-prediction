# Architecture

## Overview

This project is an end-to-end employee attrition prediction system built as a
modular Python application. It includes:

- a training workflow for data ingestion, preprocessing, feature-store sync, and model training
- a serving layer with both browser UI and JSON API
- experiment tracking with MLflow
- monitoring with Prometheus and Grafana
- containerized local execution with Docker Compose
- cloud deployment scaffolding with Pulumi and AWS

The system is organized so that training and serving are separated, while both
still share the same generated artifacts.

## High-Level Flow

1. Raw employee attrition data is read from `data-source/employee_attrition_clean.csv`.
2. The training pipeline splits the dataset into train and test sets.
3. The transformation layer preprocesses features and stores feature metadata in the local Feast repository.
4. The trainer evaluates candidate models, logs experiments to MLflow, and saves the best model.
5. The Flask app loads the saved preprocessor and model for inference.
6. Users interact through either:
   - the browser form at `/`
   - the prediction API at `/predict`
7. Runtime metrics are exposed at `/metrics` for Prometheus.
8. Grafana reads Prometheus data and visualizes service health, latency, and prediction activity.

## Main Components

### 1. Training Entrypoint

The main CLI entrypoint is [main.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/main.py).

It supports two modes:

- `train`
- `serve`

For training, `main.py train` calls the training pipeline and writes logs to the
local `logs/` directory.

### 2. Training Pipeline

The training orchestration lives in [src/pipelines/training_pipeline.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/pipelines/training_pipeline.py).

It executes the following sequence:

1. `DataIngestion`
2. `DataTransformation`
3. `ModelTrainer`

This keeps orchestration separate from component logic.

### 3. Data Ingestion

The ingestion layer is [src/components/data_ingestion.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/components/data_ingestion.py).

Responsibilities:

- read the cleaned dataset
- save a raw copy under `artifacts/data_ingestion/`
- perform a stratified train/test split on `Attrition`
- write:
  - `train.csv`
  - `test.csv`

### 4. Data Transformation

The preprocessing layer is [src/components/data_transformation.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/components/data_transformation.py).

Responsibilities:

- define numeric and categorical feature groups
- build sklearn preprocessing pipelines
- impute missing values
- cap numeric outliers using the custom `IQRCapper`
- scale numeric features
- one-hot encode categorical features
- save the fitted preprocessor to:
  - `artifacts/data_transformation/preprocessor.pkl`

This component also integrates with a local Feast repository:

- writes parquet feature files into `feature_repo/data/`
- updates feature metadata in `feature_repo/feature_views_metadata.json`
- applies local feature store definitions through Feast

### 5. Model Training

The model training layer is [src/components/model_trainer.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/components/model_trainer.py).

Responsibilities:

- evaluate multiple model families
- tune them with `GridSearchCV`
- compute business-relevant metrics
- log metrics and runs to MLflow
- persist the winning estimator to:
  - `artifacts/model_trainer/model.pkl`

The current model candidates include:

- Logistic Regression
- Decision Tree
- Random Forest

Model selection is based primarily on F1 score rather than plain accuracy.

### 6. Saved Artifacts

The generated artifacts are the interface between training and serving.

Important artifact paths:

- `artifacts/data_ingestion/train.csv`
- `artifacts/data_ingestion/test.csv`
- `artifacts/data_transformation/preprocessor.pkl`
- `artifacts/model_trainer/model.pkl`
- `feature_repo/`
- `mlruns/`

These are consumed later by the serving layer and monitoring stack.

## Serving Architecture

### 7. Prediction Pipeline

The inference logic lives in [src/pipelines/prediction_pipeline.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/pipelines/prediction_pipeline.py).

Responsibilities:

- define the prediction input schema through `CustomData`
- convert incoming values into a pandas DataFrame
- load the fitted preprocessor
- load the trained model
- transform the incoming features
- return the predicted attrition label

This layer isolates model loading and feature transformation from Flask routing.

### 8. Flask App

The application server is [app.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/app.py).

It provides:

- `GET /`
  - browser-based prediction UI
- `POST /`
  - form submission for prediction
- `GET /health`
  - readiness check for model artifacts
- `GET /predict`
  - redirects browser users to `/`
- `POST /predict`
  - JSON prediction API
- `GET /metrics`
  - Prometheus metrics endpoint

The Flask app is both the user-facing frontend and the lightweight inference API.

### 9. HTML UI

The user interface is [templates/index.html](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/templates/index.html).

Responsibilities:

- collect all required employee input fields
- submit them to the Flask backend
- display:
  - predicted attrition label
  - high/low risk result

This allows non-technical users to use the model without JSON tools.

## Observability

### 10. Logging

Application logs are written into `logs/`.

Logging is configured centrally in [src/logger.py](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/src/logger.py).

### 11. MLflow

MLflow is used for experiment tracking and model comparison.

Stored under:

- `mlruns/`

MLflow captures:

- experiment runs
- tuned parameters
- train/test metrics
- model artifacts

### 12. Prometheus Metrics

The Flask app exposes runtime metrics using `prometheus_client`.

Current metric families include:

- HTTP request totals
- HTTP latency histogram
- prediction request totals by source and result
- artifact readiness gauge

These metrics are served through `/metrics`.

### 13. Grafana

Grafana dashboards are provisioned from:

- `monitoring/grafana/`

Prometheus configuration is stored in:

- `monitoring/prometheus/prometheus.yml`

The dashboard layer is intended to visualize:

- health of the app
- request traffic
- latency
- prediction activity
- service readiness

## Containers and Runtime

### 14. Docker

The project Docker image is defined in [Dockerfile](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/Dockerfile).

The image contains:

- application code
- templates
- data source files
- current training artifacts
- feature repo files

### 15. Docker Compose

Local orchestration is defined in:

- [docker-compose.yaml](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/docker-compose.yaml)
- [docker-compose.prod.yaml](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/docker-compose.prod.yaml)

The compose stack can run:

- trainer
- web app
- MLflow UI
- Prometheus
- Grafana

This gives one-command local reproducibility for training, serving, and monitoring.

## Infrastructure

### 16. Pulumi

Cloud provisioning is scaffolded under:

- `infrastructure/`

The Pulumi project currently provisions AWS resources for container deployment.

Planned cloud responsibilities:

- ECR repository
- App Runner service
- IAM role for image access
- CloudWatch log group

This layer is intentionally separated from the application code so infra changes
do not require editing the model pipeline itself.

## Architectural Strengths

This architecture has a few strong properties:

- training and serving are separated cleanly
- artifacts create a stable contract between offline and online steps
- observability is built in rather than added later
- local reproducibility exists through Docker Compose
- cloud deployment is prepared through infrastructure-as-code

## Current Constraints

A few constraints are still worth noting:

- the deployed container currently relies on baked-in model artifacts rather than a remote artifact store
- Feast is configured locally and is closer to a development feature store than a production online/offline setup
- MLflow is currently file-backed for local use

These are acceptable for a strong local MLOps project, but would normally be the
next targets for production hardening.
