
import argparse
import gc
from dataclasses import replace
from pathlib import Path

import torch

from model.possible_configs import POSSIBLE_CONFIGS

from training.config import TrainingConfig

from training.dataset import (
    BinaryTokenDataset,
    SequentialBatchLoader,
)

from training.trainer import Trainer
from training.evaluate import evaluate


def run_experiments(
    train_files,
    val_files,
    names,
    token_budget,
    seq_len,
    batch_size,
    accumulation,
    output_dir,
):

    results = {}

    for name in names:

        model_config = POSSIBLE_CONFIGS[name]

        directory = Path(output_dir) / name

        config = replace(
            TrainingConfig(),
            model_config=model_config,
            seq_len=seq_len,
            micro_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            total_train_tokens=token_budget,
            checkpoint_dir=str(
                directory / "checkpoints"
            ),
            log_dir=str(directory / "logs"),
            activation_checkpointing=True,
        )

        train_dataset = BinaryTokenDataset(
            train_files,
            seq_len,
            model_config.vocab_size,
        )

        val_dataset = BinaryTokenDataset(
            val_files,
            seq_len,
            model_config.vocab_size,
        )

        train_loader = SequentialBatchLoader(
            train_dataset,
            batch_size,
        )

        val_loader = SequentialBatchLoader(
            val_dataset,
            batch_size,
        )

        trainer = Trainer(
            config,
            train_loader,
            val_loader,
        )

        progress = trainer.fit()

        evaluation = evaluate(
            trainer.model,
            val_loader,
            config,
            trainer.device_config,
        )

        results[name] = {
            "parameters": model_config.num_parameters,
            **progress,
            **evaluation,
        }

        trainer.logger.log({
            "event": "experiment_result",
            **results[name],
        })

        del trainer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-files",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--val-files",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(POSSIBLE_CONFIGS),
        required=True,
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=1_000_000,
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--accumulation",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--output-dir",
        default="runs/experiments",
    )

    args = parser.parse_args()

    results = run_experiments(
        args.train_files,
        args.val_files,
        args.models,
        args.tokens,
        args.seq_len,
        args.batch_size,
        args.accumulation,
        args.output_dir,
    )

    for name, result in results.items():
        print(name, result)


if __name__ == "__main__":
    main()
