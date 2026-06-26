FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOME=/app \
    MLFLOW_ALLOW_FILE_STORE=true

WORKDIR ${APP_HOME}

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app.py main.py setup.py ./
COPY src ./src
COPY templates ./templates
COPY data-source ./data-source

RUN mkdir -p \
    /app/artifacts/data_ingestion \
    /app/artifacts/data_transformation \
    /app/artifacts/model_trainer \
    /app/feature_repo/data \
    /app/mlruns \
    /app/logs

EXPOSE 5000

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "app:app"]
