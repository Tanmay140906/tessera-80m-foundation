
import argparse
from dataclasses import replace

from model.config import ModelConfig

from training.config import TrainingConfig
from training.dataset import (
    BinaryTokenDataset,
    SequentialBatchLoader,
)

from training.device import (
    detect_device,
    print_device_info,
)

from training.trainer import Trainer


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
        "--tokens",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--accumulation",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
    )

    parser.add_argument(
        "--log-dir",
        default="logs",
    )

    parser.add_argument(
        "--activation-checkpointing",
        action="store_true",
    )

    parser.add_argument(
        "--compile",
        action="store_true",
    )

    parser.add_argument(
        "--standard-loss",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    model_config = ModelConfig()

    train_dataset = BinaryTokenDataset(
        args.train_files,
        args.seq_len,
        model_config.vocab_size,
    )

    validation_dataset = BinaryTokenDataset(
        args.val_files,
        args.seq_len,
        model_config.vocab_size,
    )

    available_tokens = (
        len(train_dataset) * args.seq_len
    )

    token_budget = (
        available_tokens
        if args.tokens is None
        else min(args.tokens, available_tokens)
    )

    config = replace(
        TrainingConfig(),
        model_config=model_config,
        seq_len=args.seq_len,
        micro_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        total_train_tokens=token_budget,
        loss_chunk_size=args.chunk_size,
        activation_checkpointing=(
            args.activation_checkpointing
        ),
        compile_model=args.compile,
        memory_efficient_loss=(
            not args.standard_loss
        ),
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )

    device = detect_device()

    print_device_info(device)

    train_loader = SequentialBatchLoader(
        train_dataset,
        config.micro_batch_size,
        pin_memory=config.pin_memory,
    )

    validation_loader = SequentialBatchLoader(
        validation_dataset,
        config.micro_batch_size,
        pin_memory=config.pin_memory,
    )

    print(f"Training tokens: {token_budget:,}")
    print(f"Scheduled tokens: {config.scheduled_tokens:,}")
    print(f"Optimizer steps: {config.total_steps:,}")

    trainer = Trainer(
        config,
        train_loader,
        validation_loader,
        device_config=device,
    )

    if args.resume:
        trainer.resume()

    result = trainer.fit(
        max_steps=args.max_steps
    )

    print(result)


if __name__ == "__main__":
    main()
