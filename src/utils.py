import os
import pickle
import sys
from typing import Any

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, obj: Any) -> None:
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        logging.error("Error occurred while saving the object")
        raise CustomException(str(e), sys)


def load_object(file_path: str) -> Any:
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        logging.error("Error occurred while loading the object")
        raise CustomException(str(e), sys)
