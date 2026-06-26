# Pulumi Infrastructure

This directory provisions AWS infrastructure for the employee attrition Flask app.

## What this stack creates

- `ECR repository` for the application image
- `App Runner service` to run the container publicly
- `CloudWatch log group`
- `IAM role` so App Runner can pull the image from ECR

## Why this works with this repo

The Docker image includes:

- `templates/`
- application source
- the dataset used for training

For local Docker usage, the project mounts generated runtime state such as:

- `artifacts/`
- `feature_repo/`
- `mlruns/`

For cloud deployment, you should ensure those artifacts exist before building and
deploying the runtime image or move them to a dedicated artifact store later.

## 1. Prepare local credentials

Use the AWS CLI credentials store instead of putting access keys in a repo-local
`.env` file.

```bash
aws configure
```

Then verify the active identity:

```bash
aws sts get-caller-identity
```

Optional local helper variables can still live in `infrastructure/.env.example`,
but that file is only documentation and should be copied manually if you want it.

## 2. Prepare Pulumi

```bash
cd infrastructure
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pulumi login --local
pulumi stack init dev
pulumi config set aws:region ap-south-1
```

If `Pulumi.dev.yaml` already exists, just select the stack:

```bash
pulumi stack select dev
```

Set the stack config values:

```bash
pulumi config set employee-attrition-infra:serviceName employee-attrition-app
pulumi config set employee-attrition-infra:appImageTag latest
pulumi config set employee-attrition-infra:cpu 1024
pulumi config set employee-attrition-infra:memory 2048
```

Preview first:

```bash
pulumi preview
```

## 3. Provision AWS resources

```bash
pulumi up
```

This returns:

- `ecr_repository_url`
- `app_runner_service_url`

The App Runner service expects an image tag of `latest` by default.

## 4. Build and push the image

From the repository root:

```bash
docker build -t employee-attrition-app:latest .
```

Authenticate Docker to ECR:

```bash
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <your-ecr-registry>
```

Tag the image:

```bash
docker tag employee-attrition-app:latest <ecr_repository_url>:latest
```

Push it:

```bash
docker push <ecr_repository_url>:latest
```

If auto deployment does not trigger immediately, run:

```bash
cd infrastructure
pulumi refresh
```

## 5. Open the app

Use the exported `app_runner_service_url` in your browser.

The health endpoint is:

```text
https://<service-url>/health
```

The user UI is:

```text
https://<service-url>/
```
