import argparse

from app import app
from src.logger import logging
from src.pipelines.training_pipeline import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Employee attrition prediction project entrypoint"
    )
    parser.add_argument(
        "command",
        choices=["train", "serve"],
        help="Run the training pipeline or start the Flask API",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for the Flask API",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the Flask API",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.command == "train":
        score = run_training_pipeline()
        logging.info("Main entrypoint finished training with score %.4f", score)
    else:
        logging.info("Starting Flask API on %s:%s", args.host, args.port)
        app.run(host=args.host, port=args.port, debug=False)
