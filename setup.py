from pathlib import Path

from setuptools import find_packages, setup

PROJECT_ROOT = Path(__file__).resolve().parent
README_PATH = PROJECT_ROOT / "EMPLOYEE_ATTRITION_PREDICTION.md"
REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"

requirements = REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
long_description = README_PATH.read_text(encoding="utf-8")

setup(
    name="employee-attrition-prediction",
    version="0.1.0",
    description="End-to-end employee attrition prediction MLOps project",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    include_package_data=True,
    install_requires=requirements,
    python_requires=">=3.9",
)
