import logging
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from feast import Entity, FeatureStore, FeatureView, Field, FileSource
from feast.types import Bool, Float32, Int64, String
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(
        "artifacts", "data_transformation", "preprocessor.pkl"
    )
    feature_store_repo_path: str = "feature_repo"
    feature_metadata_file_path: str = os.path.join(
        "feature_repo", "feature_views_metadata.json"
    )


class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor: float = 1.5):
        self.factor = factor
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X, y=None):
        try:
            X = pd.DataFrame(X).copy()

            for col in X.columns:
                q1 = X[col].quantile(0.25)
                q3 = X[col].quantile(0.75)
                iqr = q3 - q1

                lower_limit = q1 - self.factor * iqr
                upper_limit = q3 + self.factor * iqr
                self.bounds_[col] = (lower_limit, upper_limit)

            return self
        except Exception as e:
            raise CustomException(str(e), sys)

    def transform(self, X):
        try:
            X = pd.DataFrame(X).copy()

            for col in X.columns:
                lower_limit, upper_limit = self.bounds_[col]
                X[col] = X[col].clip(lower=lower_limit, upper=upper_limit)

            return X
        except Exception as e:
            raise CustomException(str(e), sys)


class DataTransformation:
    def __init__(self):
        try:
            self.data_transformation_config = DataTransformationConfig()
            self.feature_view_features = self._load_feature_metadata()

            repo_path = os.path.abspath(
                self.data_transformation_config.feature_store_repo_path
            )
            os.makedirs(os.path.join(repo_path, "data"), exist_ok=True)

            feature_store_yaml_path = os.path.join(repo_path, "feature_store.yaml")
            feature_store_yaml = (
                "\n".join(
                    [
                        "project: employee_attrition_prediction",
                        "provider: local",
                        "registry: data/registry.db",
                        "online_store:",
                        "    type: sqlite",
                        "offline_store:",
                        "    type: file",
                        "entity_key_serialization_version: 3",
                    ]
                )
                + "\n"
            )

            with open(feature_store_yaml_path, "w") as file_obj:
                file_obj.write(feature_store_yaml)

            logging.info(
                "Created feature store configuration at %s", feature_store_yaml_path
            )

            self.feature_store = FeatureStore(repo_path=repo_path)
            logging.info("Feature store initialized successfully")
        except Exception as e:
            logging.info("Error occurred during data transformation")
            raise CustomException(str(e), sys)

    def _load_feature_metadata(self) -> dict[str, list[str]]:
        metadata_path = self.data_transformation_config.feature_metadata_file_path
        if not os.path.exists(metadata_path):
            return {}

        try:
            with open(metadata_path, "r", encoding="utf-8") as file_obj:
                metadata = json.load(file_obj)
                return {
                    str(entity_id): [str(feature) for feature in features]
                    for entity_id, features in metadata.items()
                }
        except Exception as e:
            raise CustomException(str(e), sys)

    def _save_feature_metadata(self) -> None:
        try:
            metadata_path = self.data_transformation_config.feature_metadata_file_path
            os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
            with open(metadata_path, "w", encoding="utf-8") as file_obj:
                json.dump(self.feature_view_features, file_obj, indent=4)
        except Exception as e:
            raise CustomException(str(e), sys)

    def get_data_transformation_obj(self) -> ColumnTransformer:
        try:
            numerical_feature = [
                "Age",
                "DailyRate",
                "DistanceFromHome",
                "Education",
                "EnvironmentSatisfaction",
                "HourlyRate",
                "JobInvolvement",
                "JobLevel",
                "JobSatisfaction",
                "MonthlyIncome",
                "MonthlyRate",
                "NumCompaniesWorked",
                "PercentSalaryHike",
                "PerformanceRating",
                "RelationshipSatisfaction",
                "StockOptionLevel",
                "TotalWorkingYears",
                "TrainingTimesLastYear",
                "WorkLifeBalance",
                "YearsAtCompany",
                "YearsInCurrentRole",
                "YearsSinceLastPromotion",
                "YearsWithCurrManager",
            ]

            categorical_feature = [
                "BusinessTravel",
                "Department",
                "EducationField",
                "Gender",
                "JobRole",
                "MaritalStatus",
                "OverTime",
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("outlier_capper", IQRCapper()),
                    ("scaler", StandardScaler()),
                ]
            )

            try:
                onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", onehot),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_feature),
                    ("cat_pipeline", cat_pipeline, categorical_feature),
                ]
            )

            return preprocessor
        except Exception as e:
            raise CustomException(str(e), sys)

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> tuple[np.ndarray, np.ndarray, str]:
        try:
            train_data = pd.read_csv(train_path)
            test_data = pd.read_csv(test_path)

            logging.info("Read train and test data completed")
            logging.info("Obtaining preprocessing object")

            preprocessing_obj = self.get_data_transformation_obj()
            target_column_name = "Attrition"

            input_feature_train_df = train_data.drop(columns=[target_column_name])
            target_feature_train_df = train_data[target_column_name]

            input_feature_test_df = test_data.drop(columns=[target_column_name])
            target_feature_test_df = test_data[target_column_name]

            logging.info(
                "Applying preprocessing object on training and testing datasets"
            )

            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            logging.info("Starting feature store operations")
            self.push_features_to_store(train_data.copy(), "train")
            self.push_features_to_store(test_data.copy(), "test")

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj,
            )

            logging.info("Saved preprocessing object successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            logging.error("Error in data transformation: %s", str(e))
            raise CustomException(str(e), sys)

    def _infer_feast_field(self, column_name: str, series: pd.Series) -> Field:
        if pd.api.types.is_bool_dtype(series):
            return Field(name=column_name, dtype=Bool)

        if pd.api.types.is_integer_dtype(series):
            return Field(name=column_name, dtype=Int64)

        if pd.api.types.is_float_dtype(series):
            return Field(name=column_name, dtype=Float32)

        return Field(name=column_name, dtype=String)

    def push_features_to_store(self, df: pd.DataFrame, entity_id: str) -> None:
        try:
            if "event_timestamp" not in df.columns:
                df["event_timestamp"] = pd.Timestamp.now()

            if "entity_id" not in df.columns:
                df["entity_id"] = np.arange(len(df), dtype=np.int64)

            data_path = os.path.join(
                self.data_transformation_config.feature_store_repo_path, "data"
            )
            os.makedirs(data_path, exist_ok=True)

            parquet_path = os.path.join(data_path, f"{entity_id}_features.parquet")
            df.to_parquet(parquet_path, index=False)
            logging.info("Saved feature data to %s", parquet_path)

            feature_columns = [
                col
                for col in df.columns
                if col not in {"entity_id", "event_timestamp", "Attrition"}
            ]
            self.feature_view_features[entity_id] = feature_columns
            self._save_feature_metadata()

            schema = [
                self._infer_feast_field(col, df[col])
                for col in self.feature_view_features[entity_id]
            ]

            entity = Entity(
                name="entity_id",
                join_keys=["entity_id"],
            )
            data_source = FileSource(
                path=f"data/{entity_id}_features.parquet",
                timestamp_field="event_timestamp",
            )
            feature_view = FeatureView(
                name=f"{entity_id}_features",
                entities=[entity],
                schema=schema,
                source=data_source,
                online=True,
            )

            self.feature_store.apply([entity, feature_view])
            self.feature_store.materialize_incremental(pd.Timestamp.now().to_pydatetime())
            logging.info("Pushed %s features to Feast", entity_id)
        except Exception as e:
            logging.error("Error in push_features_to_store: %s", str(e))
            raise CustomException(str(e), sys)

    def retrieve_features_from_store(
        self, df: pd.DataFrame, entity_id: str
    ) -> pd.DataFrame:
        try:
            feature_names = self.feature_view_features.get(entity_id)
            if not feature_names:
                raise ValueError(
                    f"No stored feature view metadata found for entity_id='{entity_id}'"
                )

            online_features = self.feature_store.get_online_features(
                features=[f"{entity_id}_features:{name}" for name in feature_names],
                entity_rows=[{"entity_id": int(i)} for i in range(len(df))],
            ).to_df()

            logging.info("Retrieved features for %s from Feast", entity_id)
            return online_features
        except Exception as e:
            logging.error("Error in retrieve_features_from_store: %s", str(e))
            raise CustomException(str(e), sys)
