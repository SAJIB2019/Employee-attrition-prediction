# Employee Attrition Prediction

End-to-end MLOps project for predicting whether an employee is likely to leave
the organization.

## What this project includes

- modular training pipeline
- Flask UI and prediction API
- local experiment tracking with MLflow
- local feature-store integration with Feast
- Prometheus and Grafana monitoring
- Docker Compose for local orchestration
- Pulumi scaffolding for AWS deployment

## Repository layout

- `src/components/`
  - ingestion, transformation, training, monitoring
- `src/pipelines/`
  - training and prediction pipelines
- `app.py`
  - Flask UI and API
- `templates/`
  - browser UI
- `monitoring/`
  - Prometheus and Grafana config
- `infrastructure/`
  - Pulumi AWS stack
- `docs/`
  - architecture documentation and diagrams

## Local Python run

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train the model:

```bash
python main.py train
```

Serve the app:

```bash
python main.py serve --port 5001
```

Open:

- App UI: `http://127.0.0.1:5001/`
- Health: `http://127.0.0.1:5001/health`
- Metrics: `http://127.0.0.1:5001/metrics`

## Docker run

Copy the local config example:

```bash
cp .env.example .env
```

Train once in Docker:

```bash
docker compose --profile training run --rm trainer
```

Start the local stack:

```bash
docker compose up --build
```

Open:

- App UI: `http://127.0.0.1:5001/`
- MLflow: `http://127.0.0.1:5002/`
- Prometheus: `http://127.0.0.1:9090/`
- Grafana: `http://127.0.0.1:3000/`

## Infrastructure

AWS deployment scaffolding is under `infrastructure/`.

Use standard local AWS credentials instead of storing cloud secrets in the repo:

```bash
aws configure
aws sts get-caller-identity
```

Then follow:

- [infrastructure/README.md](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/infrastructure/README.md)

## Documentation

- Architecture: [docs/ARCHITECTURE.md](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/docs/ARCHITECTURE.md)
- Mermaid diagram: [docs/diagrams/architecture.mmd](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/docs/diagrams/architecture.mmd)
- Runbook: [RUNBOOK.md](/Users/sohelranasajib/MLOPS%20%20EMPLOYEE%20ATTRITION%20PREDICTION/RUNBOOK.md)
