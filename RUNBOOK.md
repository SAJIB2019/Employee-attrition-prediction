# Runbook

## Local app and Docker configuration

Create a local env file from the committed example:

```bash
cp .env.example .env
```

Adjust ports or the Grafana admin password if needed.

### Local Docker flow

Train once:

```bash
docker compose --profile training run --rm trainer
```

Start the stack:

```bash
docker compose up --build
```

Services:

- App UI: `http://127.0.0.1:5001/`
- MLflow: `http://127.0.0.1:5002/`
- Prometheus: `http://127.0.0.1:9090/`
- Grafana: `http://127.0.0.1:3000/`

## Infrastructure workflow

Do not store AWS access keys in project `.env` files.

Use the AWS CLI credential store:

```bash
aws configure
aws sts get-caller-identity
```

Then deploy Pulumi from `infrastructure/`:

```bash
cd infrastructure
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pulumi login --local
pulumi stack init dev
pulumi config set aws:region ap-south-1
pulumi config set employee-attrition-infra:serviceName employee-attrition-app
pulumi config set employee-attrition-infra:appImageTag latest
pulumi config set employee-attrition-infra:cpu 1024
pulumi config set employee-attrition-infra:memory 2048
pulumi preview
pulumi up
```
