import os
import sys
import time
from typing import Any

from flask import Flask, Response, g, jsonify, redirect, render_template, request, url_for
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.exception import CustomException
from src.logger import logging
from src.pipelines.prediction_pipeline import CustomData, PredictionPipeline

app = Flask(__name__)

HTTP_REQUESTS_TOTAL = Counter(
    "employee_attrition_http_requests_total",
    "Total HTTP requests handled by the Flask app",
    ["method", "endpoint", "status_code"],
)
HTTP_REQUEST_LATENCY_SECONDS = Histogram(
    "employee_attrition_http_request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
)
PREDICTION_REQUESTS_TOTAL = Counter(
    "employee_attrition_prediction_requests_total",
    "Total prediction requests grouped by source and result",
    ["source", "status", "prediction"],
)
ARTIFACTS_READY = Gauge(
    "employee_attrition_artifacts_ready",
    "Whether required model artifacts are present on disk",
)


REQUIRED_FIELDS: dict[str, type] = {
    "age": int,
    "daily_rate": int,
    "distance_from_home": int,
    "education": int,
    "environment_satisfaction": int,
    "hourly_rate": int,
    "job_involvement": int,
    "job_level": int,
    "job_satisfaction": int,
    "monthly_income": int,
    "monthly_rate": int,
    "num_companies_worked": int,
    "percent_salary_hike": int,
    "performance_rating": int,
    "relationship_satisfaction": int,
    "stock_option_level": int,
    "total_working_years": int,
    "training_times_last_year": int,
    "work_life_balance": int,
    "years_at_company": int,
    "years_in_current_role": int,
    "years_since_last_promotion": int,
    "years_with_curr_manager": int,
    "business_travel": str,
    "department": str,
    "education_field": str,
    "gender": str,
    "job_role": str,
    "marital_status": str,
    "over_time": str,
}

FORM_OPTIONS: dict[str, list[str]] = {
    "business_travel": ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
    "department": ["Sales", "Research & Development", "Human Resources"],
    "education_field": [
        "Life Sciences",
        "Medical",
        "Marketing",
        "Technical Degree",
        "Human Resources",
        "Other",
    ],
    "gender": ["Female", "Male"],
    "job_role": [
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources",
    ],
    "marital_status": ["Single", "Married", "Divorced"],
    "over_time": ["Yes", "No"],
}

FIELD_LABELS: dict[str, str] = {
    "age": "Age",
    "daily_rate": "Daily Rate",
    "distance_from_home": "Distance From Home",
    "education": "Education",
    "environment_satisfaction": "Environment Satisfaction",
    "hourly_rate": "Hourly Rate",
    "job_involvement": "Job Involvement",
    "job_level": "Job Level",
    "job_satisfaction": "Job Satisfaction",
    "monthly_income": "Monthly Income",
    "monthly_rate": "Monthly Rate",
    "num_companies_worked": "Num Companies Worked",
    "percent_salary_hike": "Percent Salary Hike",
    "performance_rating": "Performance Rating",
    "relationship_satisfaction": "Relationship Satisfaction",
    "stock_option_level": "Stock Option Level",
    "total_working_years": "Total Working Years",
    "training_times_last_year": "Training Times Last Year",
    "work_life_balance": "Work Life Balance",
    "years_at_company": "Years At Company",
    "years_in_current_role": "Years In Current Role",
    "years_since_last_promotion": "Years Since Last Promotion",
    "years_with_curr_manager": "Years With Current Manager",
    "business_travel": "Business Travel",
    "department": "Department",
    "education_field": "Education Field",
    "gender": "Gender",
    "job_role": "Job Role",
    "marital_status": "Marital Status",
    "over_time": "OverTime",
}

FORM_SECTIONS: list[dict[str, Any]] = [
    {
        "title": "Employee Profile",
        "fields": [
            "age",
            "education",
            "education_field",
            "gender",
            "marital_status",
            "business_travel",
            "department",
            "job_role",
        ],
    },
    {
        "title": "Compensation",
        "fields": [
            "daily_rate",
            "hourly_rate",
            "monthly_income",
            "monthly_rate",
            "percent_salary_hike",
            "stock_option_level",
        ],
    },
    {
        "title": "Work Conditions",
        "fields": [
            "distance_from_home",
            "job_level",
            "job_involvement",
            "job_satisfaction",
            "environment_satisfaction",
            "relationship_satisfaction",
            "work_life_balance",
            "over_time",
        ],
    },
    {
        "title": "Experience",
        "fields": [
            "num_companies_worked",
            "performance_rating",
            "total_working_years",
            "training_times_last_year",
            "years_at_company",
            "years_in_current_role",
            "years_since_last_promotion",
            "years_with_curr_manager",
        ],
    },
]

DEFAULT_FORM_VALUES: dict[str, Any] = {
    "age": 41,
    "daily_rate": 1102,
    "distance_from_home": 1,
    "education": 2,
    "environment_satisfaction": 2,
    "hourly_rate": 94,
    "job_involvement": 3,
    "job_level": 2,
    "job_satisfaction": 4,
    "monthly_income": 5993,
    "monthly_rate": 19479,
    "num_companies_worked": 8,
    "percent_salary_hike": 11,
    "performance_rating": 3,
    "relationship_satisfaction": 1,
    "stock_option_level": 0,
    "total_working_years": 8,
    "training_times_last_year": 0,
    "work_life_balance": 1,
    "years_at_company": 6,
    "years_in_current_role": 4,
    "years_since_last_promotion": 0,
    "years_with_curr_manager": 5,
    "business_travel": "Travel_Rarely",
    "department": "Sales",
    "education_field": "Life Sciences",
    "gender": "Female",
    "job_role": "Sales Executive",
    "marital_status": "Single",
    "over_time": "Yes",
}


def _artifact_paths() -> tuple[str, str]:
    preprocessor_path = os.path.join(
        "artifacts", "data_transformation", "preprocessor.pkl"
    )
    model_path = os.path.join("artifacts", "model_trainer", "model.pkl")
    return preprocessor_path, model_path


def _artifacts_ready() -> bool:
    preprocessor_path, model_path = _artifact_paths()
    artifacts_ready = os.path.exists(preprocessor_path) and os.path.exists(model_path)
    ARTIFACTS_READY.set(1 if artifacts_ready else 0)
    return artifacts_ready


def _validate_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    for field_name, field_type in REQUIRED_FIELDS.items():
        if field_name not in payload:
            errors.append(f"Missing required field: {field_name}")
            continue

        value = payload[field_name]
        if value is None:
            errors.append(f"Field cannot be null: {field_name}")
            continue

        # Accept ints for numeric fields while rejecting bool, since bool is a
        # subclass of int in Python and would otherwise pass silently.
        if field_type is int:
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"Field must be an integer: {field_name}")
        elif field_type is str and not isinstance(value, str):
            errors.append(f"Field must be a string: {field_name}")

    return errors


def _coerce_form_payload(form_payload: dict[str, str]) -> tuple[dict[str, Any], list[str]]:
    coerced_payload: dict[str, Any] = {}
    errors: list[str] = []

    for field_name, field_type in REQUIRED_FIELDS.items():
        raw_value = form_payload.get(field_name, "")
        if raw_value is None or str(raw_value).strip() == "":
            errors.append(f"Missing required field: {field_name}")
            continue

        if field_type is int:
            try:
                coerced_payload[field_name] = int(str(raw_value).strip())
            except ValueError:
                errors.append(f"Field must be an integer: {field_name}")
        else:
            coerced_payload[field_name] = str(raw_value).strip()

    return coerced_payload, errors


def _prediction_to_risk(prediction: str) -> str:
    return "High" if prediction == "Yes" else "Low"


def _render_home(
    *,
    values: dict[str, Any] | None = None,
    errors: list[str] | None = None,
    result: dict[str, str] | None = None,
):
    return render_template(
        "index.html",
        form_sections=FORM_SECTIONS,
        field_labels=FIELD_LABELS,
        form_options=FORM_OPTIONS,
        values=values or DEFAULT_FORM_VALUES,
        errors=errors or [],
        result=result,
    )


@app.before_request
def before_request_metrics() -> None:
    g.request_started_at = time.perf_counter()


@app.after_request
def after_request_metrics(response):
    endpoint = request.endpoint or "unknown"
    started_at = getattr(g, "request_started_at", None)
    if started_at is not None:
        HTTP_REQUEST_LATENCY_SECONDS.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(time.perf_counter() - started_at)

    HTTP_REQUESTS_TOTAL.labels(
        method=request.method,
        endpoint=endpoint,
        status_code=str(response.status_code),
    ).inc()
    return response


@app.get("/")
def home():
    return _render_home()


@app.post("/")
def predict_from_form():
    try:
        payload, coercion_errors = _coerce_form_payload(request.form.to_dict())
        if coercion_errors:
            return _render_home(values=request.form.to_dict(), errors=coercion_errors), 400

        validation_errors = _validate_payload(payload)
        if validation_errors:
            return _render_home(values=request.form.to_dict(), errors=validation_errors), 400

        custom_data = CustomData(**payload)
        input_df = custom_data.get_data_as_data_frame()

        pipeline = PredictionPipeline()
        prediction = pipeline.predict(input_df)[0]
        prediction_label = str(prediction)
        PREDICTION_REQUESTS_TOTAL.labels(
            source="ui",
            status="success",
            prediction=prediction_label,
        ).inc()
        result = {
            "prediction": prediction_label,
            "attrition_risk": _prediction_to_risk(prediction_label),
        }
        logging.info("UI prediction generated successfully")
        return _render_home(values=payload, result=result)
    except CustomException as e:
        PREDICTION_REQUESTS_TOTAL.labels(
            source="ui",
            status="error",
            prediction="error",
        ).inc()
        return _render_home(
            values=request.form.to_dict(),
            errors=[str(e)],
        ), 500
    except Exception as e:
        logging.error("Unhandled error in UI prediction route: %s", str(e))
        PREDICTION_REQUESTS_TOTAL.labels(
            source="ui",
            status="error",
            prediction="error",
        ).inc()
        return _render_home(
            values=request.form.to_dict(),
            errors=["Internal server error"],
        ), 500


@app.get("/health")
def health() -> tuple[Any, int]:
    preprocessor_path, model_path = _artifact_paths()
    artifacts_ready = _artifacts_ready()

    return (
        jsonify(
            {
                "status": "healthy" if artifacts_ready else "not_ready",
                "artifacts_ready": artifacts_ready,
                "preprocessor_exists": os.path.exists(preprocessor_path),
                "model_exists": os.path.exists(model_path),
            }
        ),
        200 if artifacts_ready else 503,
    )


@app.get("/predict")
def predict_page():
    return redirect(url_for("home"))


@app.post("/predict")
def predict() -> tuple[Any, int]:
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Request body must be valid JSON object",
                    }
                ),
                400,
            )

        validation_errors = _validate_payload(payload)
        if validation_errors:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Invalid request payload",
                        "errors": validation_errors,
                    }
                ),
                400,
            )

        custom_data = CustomData(**payload)
        input_df = custom_data.get_data_as_data_frame()

        pipeline = PredictionPipeline()
        prediction = pipeline.predict(input_df)[0]
        prediction_label = str(prediction)
        PREDICTION_REQUESTS_TOTAL.labels(
            source="api",
            status="success",
            prediction=prediction_label,
        ).inc()

        response = {
            "status": "success",
            "prediction": prediction_label,
            "attrition_risk": _prediction_to_risk(prediction_label),
        }
        logging.info("Prediction API response generated successfully")
        return jsonify(response), 200
    except CustomException as e:
        PREDICTION_REQUESTS_TOTAL.labels(
            source="api",
            status="error",
            prediction="error",
        ).inc()
        return (
            jsonify(
                {
                    "status": "error",
                    "message": str(e),
                }
            ),
            500,
        )
    except Exception as e:
        logging.error("Unhandled error in prediction endpoint: %s", str(e))
        PREDICTION_REQUESTS_TOTAL.labels(
            source="api",
            status="error",
            prediction="error",
        ).inc()
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Internal server error",
                }
            ),
            500,
        )


@app.get("/metrics")
def metrics() -> Response:
    _artifacts_ready()
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=True)
    except Exception as e:
        raise CustomException(str(e), sys)
