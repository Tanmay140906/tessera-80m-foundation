
import json
import math
import time
from pathlib import Path


def sanitize(value):

    if isinstance(value, float):

        return (
            value
            if math.isfinite(value)
            else None
        )

    if isinstance(value, dict):

        return {
            key: sanitize(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            sanitize(item)
            for item in value
        ]

    return value


class MetricsLogger:

    def __init__(self, directory):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.path = (
            self.directory / "metrics.jsonl"
        )

    def log(self, metrics):

        record = {
            "timestamp": time.time(),
            **metrics,
        }

        with self.path.open(
            "a",
            encoding="utf-8",
        ) as file:

            file.write(
                json.dumps(
                    sanitize(record),
                    allow_nan=False,
                )
                + "\n"
            )

    def print_training(self, metrics):

        print(
            f"Step {metrics['step']:,} | "
            f"Loss {metrics['loss']:.4f} | "
            f"LR {metrics['learning_rate']:.3e} | "
            f"Grad {metrics['grad_norm']:.4f} | "
            f"{metrics['tokens_per_second']:,.0f} tok/s"
        )
