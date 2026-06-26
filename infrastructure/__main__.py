import json

import pulumi
import pulumi_aws as aws

config = pulumi.Config()
service_name = config.get("serviceName") or "employee-attrition-app"
app_image_tag = config.get("appImageTag") or "latest"
cpu = config.get("cpu") or "1024"
memory = config.get("memory") or "2048"

repository = aws.ecr.Repository(
    f"{service_name}-repo",
    name=service_name,
    image_scanning_configuration=aws.ecr.RepositoryImageScanningConfigurationArgs(
        scan_on_push=True
    ),
    force_delete=True,
)

app_runner_ecr_role = aws.iam.Role(
    f"{service_name}-apprunner-ecr-role",
    assume_role_policy=json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Action": "sts:AssumeRole",
                    "Effect": "Allow",
                    "Principal": {"Service": "build.apprunner.amazonaws.com"},
                }
            ],
        }
    ),
)

aws.iam.RolePolicyAttachment(
    f"{service_name}-apprunner-ecr-policy",
    role=app_runner_ecr_role.name,
    policy_arn="arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess",
)

log_group = aws.cloudwatch.LogGroup(
    f"{service_name}-logs",
    name=f"/aws/apprunner/{service_name}",
    retention_in_days=14,
)

service = aws.apprunner.Service(
    service_name,
    service_name=service_name,
    source_configuration=aws.apprunner.ServiceSourceConfigurationArgs(
        auto_deployments_enabled=True,
        authentication_configuration=aws.apprunner.ServiceSourceConfigurationAuthenticationConfigurationArgs(
            access_role_arn=app_runner_ecr_role.arn
        ),
        image_repository=aws.apprunner.ServiceSourceConfigurationImageRepositoryArgs(
            image_identifier=repository.repository_url.apply(
                lambda url: f"{url}:{app_image_tag}"
            ),
            image_repository_type="ECR",
            image_configuration=aws.apprunner.ServiceSourceConfigurationImageRepositoryImageConfigurationArgs(
                port="5000",
                runtime_environment_variables={
                    "MLFLOW_TRACKING_URI": "file:./mlruns",
                },
            ),
        ),
    ),
    instance_configuration=aws.apprunner.ServiceInstanceConfigurationArgs(
        cpu=cpu,
        memory=memory,
    ),
    health_check_configuration=aws.apprunner.ServiceHealthCheckConfigurationArgs(
        protocol="HTTP",
        path="/health",
        healthy_threshold=1,
        unhealthy_threshold=5,
        interval=10,
        timeout=5,
    ),
)

pulumi.export("ecr_repository_url", repository.repository_url)
pulumi.export("app_runner_service_url", service.service_url)
pulumi.export("cloudwatch_log_group", log_group.name)
