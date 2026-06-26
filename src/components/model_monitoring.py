import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging


@dataclass
class ModelMonitoringConfig:
    # Keep monitoring outputs and thresholds configurable in one place so the
    # component can be reused from pipelines or APIs without hardcoded paths.
    reference_profile_file_path: str = os.path.join(
        "artifacts", "model_monitoring", "reference_profile.json"
    )
    monitoring_reports_dir: str = os.path.join("artifacts", "model_monitoring", "reports")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow_experiment_name: str = "employee_attrition_prediction"
    psi_alert_threshold: float = 0.2
    min_probability: float = 1e-6


class ModelMonitoring:
    def __init__(self) -> None:
        self.monitoring_config = ModelMonitoringConfig()
        # These fields come directly from the project architecture because they
        # are business-relevant and likely to shift when employee behavior changes.
        self.monitored_features = [
            "OverTime",
            "MonthlyIncome",
            "JobRole",
            "YearsAtCompany",
            "WorkLifeBalance",
        ]

        os.makedirs(
            os.path.dirname(self.monitoring_config.reference_profile_file_path),
            exist_ok=True,
        )
        os.makedirs(self.monitoring_config.monitoring_reports_dir, exist_ok=True)

        # Reuse the same MLflow experiment as training so monitoring and model
        # quality history stay visible in one place.
        mlflow.set_tracking_uri(self.monitoring_config.mlflow_tracking_uri)
        mlflow.set_experiment(self.monitoring_config.mlflow_experiment_name)

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        normalized_df = df.copy()
        # The source CSV contains a BOM on the first column in some environments,
        # so column cleanup avoids fragile key mismatches like "﻿Age" vs "Age".
        normalized_df.columns = [str(column).replace("\ufeff", "").strip() for column in df.columns]
        return normalized_df

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return str(value)

    @staticmethod
    def _categorical_distribution(series: pd.Series) -> dict[str, float]:
        clean_series = series.fillna("missing").astype(str)
        total = max(int(clean_series.shape[0]), 1)
        value_counts = clean_series.value_counts(dropna=False)
        return {
            str(category): float(count / total)
            for category, count in value_counts.items()
        }

    @staticmethod
    def _numeric_summary(series: pd.Series) -> dict[str, float]:
        numeric_series = pd.to_numeric(series, errors="coerce")
        return {
            "mean": float(numeric_series.mean()),
            "std": float(numeric_series.std(ddof=0)),
            "min": float(numeric_series.min()),
            "median": float(numeric_series.median()),
            "max": float(numeric_series.max()),
            "missing_ratio": float(numeric_series.isna().mean()),
        }

    @staticmethod
    def _numeric_bins(series: pd.Series, quantiles: int = 10) -> list[float]:
        numeric_series = pd.to_numeric(series, errors="coerce").dropna()
        if numeric_series.empty:
            return []

        # Quantile-based bins make PSI more stable for skewed HR features than
        # fixed-width bins because each bucket gets a meaningful reference volume.
        bins = np.quantile(numeric_series, q=np.linspace(0, 1, quantiles + 1))
        unique_bins = sorted({float(bin_edge) for bin_edge in bins})
        return unique_bins

    def _numeric_distribution(self, series: pd.Series, bins: list[float]) -> dict[str, float]:
        numeric_series = pd.to_numeric(series, errors="coerce")
        if not bins:
            return {"all": 1.0}

        if len(bins) == 1:
            bin_labels = [f"<= {bins[0]:.4f}", f"> {bins[0]:.4f}"]
            counts = pd.cut(
                numeric_series.fillna(bins[0]),
                bins=[-np.inf, bins[0], np.inf],
                labels=bin_labels,
                include_lowest=True,
            ).value_counts(sort=False)
        else:
            # Use the saved reference edges so live batches are compared against
            # exactly the same bucket boundaries used when the baseline was built.
            edges = [-np.inf, *bins[1:-1], np.inf]
            bin_labels = [f"bin_{index}" for index in range(len(edges) - 1)]
            counts = pd.cut(
                numeric_series,
                bins=edges,
                labels=bin_labels,
                include_lowest=True,
            ).value_counts(sort=False)

        total = max(int(counts.sum()), 1)
        return {str(index): float(count / total) for index, count in counts.items()}

    def _calculate_psi(
        self,
        reference_distribution: dict[str, float],
        current_distribution: dict[str, float],
    ) -> float:
        psi_value = 0.0
        epsilon = self.monitoring_config.min_probability
        all_keys = set(reference_distribution) | set(current_distribution)

        # PSI punishes shifts between the reference and current distributions.
        # A small epsilon prevents log(0) when a category appears in only one batch.
        for key in all_keys:
            expected = max(reference_distribution.get(key, 0.0), epsilon)
            observed = max(current_distribution.get(key, 0.0), epsilon)
            psi_value += (observed - expected) * math.log(observed / expected)

        return float(psi_value)

    def build_reference_profile(
        self,
        reference_df: pd.DataFrame,
        monitored_features: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            normalized_df = self._normalize_columns(reference_df)
            selected_features = monitored_features or self.monitored_features

            feature_profiles: dict[str, Any] = {}
            for feature in selected_features:
                if feature not in normalized_df.columns:
                    logging.warning("Skipped missing monitored feature: %s", feature)
                    continue

                feature_series = normalized_df[feature]
                feature_profile: dict[str, Any] = {
                    "missing_ratio": float(feature_series.isna().mean()),
                    "dtype": str(feature_series.dtype),
                }

                if pd.api.types.is_numeric_dtype(feature_series):
                    # Numeric features keep both descriptive stats and a bucketed
                    # distribution because drift can show up in either form.
                    feature_profile["feature_type"] = "numeric"
                    feature_profile["summary"] = self._numeric_summary(feature_series)
                    bins = self._numeric_bins(feature_series)
                    feature_profile["bins"] = bins
                    feature_profile["distribution"] = self._numeric_distribution(
                        feature_series, bins
                    )
                else:
                    # Categorical features only need category proportions for PSI.
                    feature_profile["feature_type"] = "categorical"
                    feature_profile["distribution"] = self._categorical_distribution(
                        feature_series
                    )

                feature_profiles[feature] = feature_profile

            reference_profile = {
                "created_at": datetime.utcnow().isoformat(),
                "row_count": int(normalized_df.shape[0]),
                "monitored_features": list(feature_profiles.keys()),
                "feature_profiles": feature_profiles,
            }

            with open(
                self.monitoring_config.reference_profile_file_path,
                "w",
                encoding="utf-8",
            ) as file_obj:
                json.dump(
                    reference_profile,
                    file_obj,
                    indent=4,
                    default=self._json_default,
                )

            logging.info(
                "Saved monitoring reference profile at %s",
                self.monitoring_config.reference_profile_file_path,
            )
            return reference_profile
        except Exception as e:
            raise CustomException(str(e), sys)

    def load_reference_profile(self) -> dict[str, Any]:
        try:
            with open(
                self.monitoring_config.reference_profile_file_path,
                "r",
                encoding="utf-8",
            ) as file_obj:
                return json.load(file_obj)
        except FileNotFoundError as e:
            raise CustomException(
                "Reference profile not found. Build it first with build_reference_profile().",
                sys,
            ) from e
        except Exception as e:
            raise CustomException(str(e), sys)

    def _monitor_single_feature(
        self,
        feature_name: str,
        current_series: pd.Series,
        reference_profile: dict[str, Any],
    ) -> dict[str, Any]:
        feature_reference = reference_profile["feature_profiles"][feature_name]
        feature_type = feature_reference["feature_type"]

        if feature_type == "numeric":
            current_distribution = self._numeric_distribution(
                current_series, feature_reference.get("bins", [])
            )
            current_summary = self._numeric_summary(current_series)
            psi_value = self._calculate_psi(
                feature_reference["distribution"], current_distribution
            )
            drift_detected = bool(
                psi_value >= self.monitoring_config.psi_alert_threshold
            )

            return {
                "feature_type": feature_type,
                "drift_score_psi": psi_value,
                "drift_detected": drift_detected,
                "reference_summary": feature_reference.get("summary", {}),
                "current_summary": current_summary,
                "reference_distribution": feature_reference["distribution"],
                "current_distribution": current_distribution,
            }

        current_distribution = self._categorical_distribution(current_series)
        psi_value = self._calculate_psi(
            feature_reference["distribution"], current_distribution
        )
        drift_detected = bool(psi_value >= self.monitoring_config.psi_alert_threshold)

        return {
            "feature_type": feature_type,
            "drift_score_psi": psi_value,
            "drift_detected": drift_detected,
            "reference_distribution": feature_reference["distribution"],
            "current_distribution": current_distribution,
        }

    def monitor_prediction_batch(
        self,
        current_df: pd.DataFrame,
        predictions: pd.Series | np.ndarray | list[Any] | None = None,
        reference_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            normalized_df = self._normalize_columns(current_df)
            loaded_reference = reference_profile or self.load_reference_profile()

            report_timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            report: dict[str, Any] = {
                "generated_at": datetime.utcnow().isoformat(),
                "row_count": int(normalized_df.shape[0]),
                "feature_monitoring": {},
                "drifted_features": [],
                "prediction_summary": {},
            }

            if predictions is not None:
                prediction_series = pd.Series(predictions, name="prediction").fillna(
                    "missing"
                )
                prediction_counts = prediction_series.astype(str).value_counts()
                # This section tracks model output behavior. Even if features do
                # not drift, a sudden jump in "Yes" predictions is worth flagging.
                report["prediction_summary"] = {
                    "prediction_counts": {
                        str(label): int(count)
                        for label, count in prediction_counts.items()
                    },
                    "prediction_ratios": {
                        str(label): float(count / max(int(prediction_series.shape[0]), 1))
                        for label, count in prediction_counts.items()
                    },
                }

            for feature_name in loaded_reference["monitored_features"]:
                if feature_name not in normalized_df.columns:
                    report["feature_monitoring"][feature_name] = {
                        "error": "Feature missing in current batch"
                    }
                    report["drifted_features"].append(feature_name)
                    continue

                feature_report = self._monitor_single_feature(
                    feature_name=feature_name,
                    current_series=normalized_df[feature_name],
                    reference_profile=loaded_reference,
                )
                report["feature_monitoring"][feature_name] = feature_report

                if feature_report["drift_detected"]:
                    report["drifted_features"].append(feature_name)

            report["drifted_feature_count"] = int(len(report["drifted_features"]))
            report["drift_detected"] = bool(report["drifted_feature_count"] > 0)

            report_file_path = os.path.join(
                self.monitoring_config.monitoring_reports_dir,
                f"monitoring_report_{report_timestamp}.json",
            )
            with open(report_file_path, "w", encoding="utf-8") as file_obj:
                json.dump(report, file_obj, indent=4, default=self._json_default)

            # A single monitoring run in MLflow makes it easier to inspect drift
            # history alongside model-training runs without introducing more tools.
            with mlflow.start_run(run_name=f"monitoring_{report_timestamp}"):
                mlflow.log_param("monitoring_batch_size", int(normalized_df.shape[0]))
                mlflow.log_param("monitoring_report_path", report_file_path)
                mlflow.log_metric(
                    "drifted_feature_count", float(report["drifted_feature_count"])
                )

                if predictions is not None:
                    total_predictions = max(
                        int(sum(report["prediction_summary"]["prediction_counts"].values())),
                        1,
                    )
                    yes_predictions = int(
                        report["prediction_summary"]["prediction_counts"].get("Yes", 0)
                    )
                    mlflow.log_metric("prediction_count_total", float(total_predictions))
                    mlflow.log_metric(
                        "prediction_ratio_yes", float(yes_predictions / total_predictions)
                    )

                for feature_name, feature_report in report["feature_monitoring"].items():
                    if "drift_score_psi" in feature_report:
                        mlflow.log_metric(
                            f"{feature_name}_psi", float(feature_report["drift_score_psi"])
                        )

            logging.info("Saved monitoring report at %s", report_file_path)
            return report
        except Exception as e:
            raise CustomException(str(e), sys)

    def build_reference_profile_from_csv(
        self,
        csv_path: str,
        monitored_features: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            reference_df = pd.read_csv(csv_path)
            return self.build_reference_profile(reference_df, monitored_features)
        except Exception as e:
            raise CustomException(str(e), sys)

    def monitor_prediction_batch_from_csv(
        self,
        csv_path: str,
        prediction_column: str | None = None,
        reference_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            current_df = pd.read_csv(csv_path)
            predictions = None

            if prediction_column and prediction_column in current_df.columns:
                predictions = current_df[prediction_column].copy()
                current_df = current_df.drop(columns=[prediction_column])

            return self.monitor_prediction_batch(
                current_df=current_df,
                predictions=predictions,
                reference_profile=reference_profile,
            )
        except Exception as e:
            raise CustomException(str(e), sys)


if __name__ == "__main__":
    monitor = ModelMonitoring()
    baseline_path = os.path.join("artifacts", "data_ingestion", "train.csv")
    batch_path = os.path.join("artifacts", "data_ingestion", "test.csv")

    if os.path.exists(baseline_path):
        monitor.build_reference_profile_from_csv(baseline_path)

    if os.path.exists(batch_path):
        monitoring_report = monitor.monitor_prediction_batch_from_csv(batch_path)
        logging.info("Monitoring summary: %s", monitoring_report)
