from typing import Any

from src.logger import logging


class CustomException(Exception):
    """ "
    Custom exception class to provide detailed error information to the ml pipeline.
    Inherits form the base Exception class.
    """

    def __init__(self, error_message: str, error_detail: Any) -> None:
        """
        Initialize the CustomException with detailed error information.
        Args:
            error_message: The original error message.
            error_detail: System information about the error (from sys).
        """
        super().__init__(error_message)
        self.error_message = error_message
        self.error_detail = self._generated_detail_error_message(
            error_message, error_detail
        )

    @staticmethod
    def _generated_detail_error_message(error_message: str, error_detail: Any) -> str:
        """
        Generate a detailed error message.
        Args:
            error_message: The original error message.
            error_detail: System information about the error (from sys).
        Returns:
            A detailed error message.
        """
        # Get the exception traceback
        _, _, exc_tb = error_detail.exc_info()
        # Extract file name where the exception occurred
        file_name = exc_tb.tb_frame.f_code.co_filename
        # Create detailed error message
        detailed_message = (
            f"\nError occurred in python script:"
            f"\nfile: {file_name}"
            f"\n Line number: {exc_tb.tb_lineno}"
            f"\n Error message: {str(error_message)}"
        )
        # Log the error
        logging.error(detailed_message)
        return detailed_message
