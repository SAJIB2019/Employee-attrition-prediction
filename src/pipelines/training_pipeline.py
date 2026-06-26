import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


def run_training_pipeline() -> float:
    try:
        logging.info("Training pipeline started")

        data_ingestion = DataIngestion()
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
        logging.info(
            "Data ingestion completed with train path %s and test path %s",
            train_data_path,
            test_data_path,
        )

        data_transformation = DataTransformation()
        train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
            train_data_path, test_data_path
        )
        logging.info("Data transformation completed successfully")

        model_trainer = ModelTrainer()
        model_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
        logging.info(
            "Model training completed successfully with best F1 score %.4f",
            model_score,
        )

        return model_score
    except Exception as e:
        raise CustomException(str(e), sys)


if __name__ == "__main__":
    run_training_pipeline()
