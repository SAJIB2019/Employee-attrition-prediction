import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypedDict

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.sklearn import log_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


# TypedDict keeps the nested config/result mappings readable for both humans and
# static type checkers, which avoids "object has no attribute/items" errors.
class ModelDefinition(TypedDict):
    estimator: Any
    params: dict[str, list[Any]]


# Each trained model is stored with its fitted estimator and numeric metrics so
# the best candidate can be selected safely later.
class ModelResult(TypedDict):
    model: Any
    metrics: dict[str, float]


@dataclass
class ModelTrainerConfig:
    # Keep output locations and MLflow settings in one place so the trainer can
    # be moved or reconfigured without touching the training logic itself.
    trained_model_file_path: str = os.path.join(
        "artifacts", "model_trainer", "model.pkl"
    )
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow_experiment_name: str = "employee_attrition_prediction"


class ModelTrainer:
    def __init__(self) -> None:
        self.model_trainer_config = ModelTrainerConfig()
        # MLflow is initialized once here so every training run inside this
        # class writes to the same tracking backend and experiment.
        mlflow.set_tracking_uri(self.model_trainer_config.mlflow_tracking_uri)
        mlflow.set_experiment(self.model_trainer_config.mlflow_experiment_name)
        # A timestamp suffix keeps MLflow run names unique across executions.
        self.run_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")

    @staticmethod
    def _prepare_target(y: np.ndarray) -> np.ndarray:
        # Training arrays come from numpy concatenation; ravel() guarantees the
        # target is a 1D vector in the shape scikit-learn expects.
        return np.asarray(y).ravel()

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()

        # Cast to plain Python float so MLflow logging and static type checking
        # are both consistent with the declared return type.
        # "Yes" is treated as the positive class because that is the attrition
        # event the business usually cares most about detecting.
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, pos_label="Yes", zero_division=0)
            ),
            "recall": float(
                recall_score(y_true, y_pred, pos_label="Yes", zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_true, y_pred, pos_label="Yes", zero_division=0)
            ),
        }

    @staticmethod
    def _compute_roc_auc(
        model: Any, X_test: np.ndarray, y_test: np.ndarray
    ) -> float | None:
        y_test = np.asarray(y_test).ravel()

        # ROC-AUC only makes sense when probability scores are available and the
        # test split contains both classes.
        if not hasattr(model, "predict_proba"):
            return None

        if len(np.unique(y_test)) < 2:
            return None

        class_labels = list(model.classes_)
        if "Yes" not in class_labels:
            return None

        yes_class_index = class_labels.index("Yes")
        y_score = model.predict_proba(X_test)[:, yes_class_index]
        y_true_binary = np.where(y_test == "Yes", 1, 0)
        return float(roc_auc_score(y_true_binary, y_score))

    def _train_single_model(
        self,
        model_name: str,
        estimator: Any,
        param_grid: dict[str, list[Any]],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> tuple[Any, dict[str, float]]:
        try:
            with mlflow.start_run(run_name=f"{model_name}_{self.run_suffix}"):
                logging.info("Started training model: %s", model_name)
                mlflow.log_param("model_name", model_name)

                # Each model gets its own grid search so we can compare tuned
                # versions instead of comparing only default sklearn settings.
                grid_search = GridSearchCV(
                    estimator=estimator,
                    param_grid=param_grid,
                    cv=5,
                    # Attrition is imbalanced, so weighted F1 is more useful
                    # than accuracy for comparing candidate models.
                    scoring="f1_weighted",
                    n_jobs=1,
                    verbose=0,
                )
                grid_search.fit(X_train, y_train)

                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                mlflow.log_params(best_params)
                mlflow.log_metric("cv_best_score", grid_search.best_score_)

                # Train and test predictions are both logged so you can spot
                # overfitting later by comparing both metric groups.
                train_predictions = best_model.predict(X_train)
                test_predictions = best_model.predict(X_test)

                train_metrics = self._compute_metrics(y_train, train_predictions)
                test_metrics = self._compute_metrics(y_test, test_predictions)

                mlflow.log_metrics(
                    {f"train_{key}": value for key, value in train_metrics.items()}
                )
                mlflow.log_metrics(
                    {f"test_{key}": value for key, value in test_metrics.items()}
                )

                test_roc_auc = self._compute_roc_auc(best_model, X_test, y_test)
                if test_roc_auc is not None:
                    test_metrics["roc_auc"] = test_roc_auc
                    mlflow.log_metric("test_roc_auc", test_roc_auc)

                # Store each best estimator in MLflow so runs remain inspectable
                # even if it is not the final selected model.
                log_model(best_model, artifact_path=f"{model_name}_model")
                logging.info(
                    "Completed training model: %s with test f1_score %.4f",
                    model_name,
                    test_metrics["f1_score"],
                )

                return best_model, test_metrics
        except Exception as e:
            raise CustomException(str(e), sys)

    def initiate_model_trainer(
        self, train_array: np.ndarray, test_array: np.ndarray
    ) -> float:
        try:
            logging.info("Entered model trainer component")

            # Data transformation returns a single numpy array where the last
            # column is the target and every earlier column is a feature.
            X_train = train_array[:, :-1]
            y_train = self._prepare_target(train_array[:, -1])
            X_test = test_array[:, :-1]
            y_test = self._prepare_target(test_array[:, -1])

            # These are reasonable baseline models for structured HR tabular
            # data and give a mix of linear, tree, and ensemble behavior.
            models: dict[str, ModelDefinition] = {
                "LogisticRegression": {
                    "estimator": LogisticRegression(max_iter=1000),
                    "params": {
                        "class_weight": ["balanced"],
                        "C": [0.01, 0.1, 1.0, 10.0],
                        "solver": ["liblinear", "lbfgs"],
                    },
                },
                "DecisionTreeClassifier": {
                    "estimator": DecisionTreeClassifier(random_state=42),
                    "params": {
                        "class_weight": ["balanced"],
                        "criterion": ["gini", "entropy", "log_loss"],
                        "max_depth": [3, 5, 8, None],
                        "min_samples_split": [2, 5, 10],
                    },
                },
                "RandomForestClassifier": {
                    "estimator": RandomForestClassifier(random_state=42),
                    "params": {
                        "class_weight": ["balanced"],
                        "n_estimators": [50, 100, 200],
                        "max_depth": [5, 10, None],
                        "min_samples_split": [2, 5, 10],
                    },
                },
            }

            model_results: dict[str, ModelResult] = {}

            # Train every candidate with its own hyperparameter grid and keep
            # the best fitted estimator plus its evaluation metrics.
            for model_name, config in models.items():
                best_model, metrics = self._train_single_model(
                    model_name=model_name,
                    estimator=config["estimator"],
                    param_grid=config["params"],
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                )
                model_results[model_name] = {
                    "model": best_model,
                    "metrics": metrics,
                }

            # Final selection is based on test F1 because false negatives and
            # class imbalance matter more here than raw accuracy alone.
            best_model_name, best_result = max(
                model_results.items(), key=lambda item: item[1]["metrics"]["f1_score"]
            )
            best_model = best_result["model"]
            best_metrics = best_result["metrics"]

            # This summary run makes it easy to compare the final winner
            # against the other candidates from one consolidated MLflow run.
            with mlflow.start_run(run_name=f"best_model_summary_{self.run_suffix}"):
                mlflow.log_param("best_model_name", best_model_name)
                mlflow.log_metrics(
                    {
                        f"{name}_test_f1_score": result["metrics"]["f1_score"]
                        for name, result in model_results.items()
                    }
                )
                mlflow.log_metrics(
                    {
                        f"best_{metric_name}": metric_value
                        for metric_name, metric_value in best_metrics.items()
                    }
                )

            # Persist the single winning estimator for the prediction pipeline.
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            logging.info(
                "Best model selected: %s with metrics %s",
                best_model_name,
                best_metrics,
            )
            return float(best_metrics["f1_score"])
        except Exception as e:
            raise CustomException(str(e), sys)
