import logging
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join("artifacts/data_ingestion", "train.csv")
    test_data_path: str = os.path.join("artifacts/data_ingestion", "test.csv")
    raw_data_path: str = os.path.join("artifacts/data_ingestion", "raw.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[str, str]:
        try:
            logging.info("Data Ingestion has been started")
            data = pd.read_csv(
                os.path.join("data-source", "employee_attrition_clean.csv"),
                encoding="utf-8-sig",
            )
            logging.info("Data reading has been completed")
            os.makedirs(
                os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True
            )
            logging.info("Raw data directory has been created")
            data.to_csv(self.ingestion_config.raw_data_path, index=False)
            logging.info("Raw data has been stored")
            stratify_target = data["Attrition"] if "Attrition" in data.columns else None
            train_set, test_set = train_test_split(
                data,
                test_size=0.2,
                random_state=42,
                stratify=stratify_target,
            )
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)
            logging.info("Data ingestion has been completed")
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            logging.info("Error occurred during data ingestion")
            raise CustomException(str(e), sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_data_path, test_data_path = obj.initiate_data_ingestion()
    logging.info(f"Train data path: {train_data_path}")
    logging.info(f"Test data path: {test_data_path}")
