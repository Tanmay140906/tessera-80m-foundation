
import tempfile
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from model.config import ModelConfig

from training.config import TrainingConfig

from training.dataset import (
    BinaryTokenDataset,
    SequentialBatchLoader,
)

from training.trainer import Trainer

from training.evaluate import evaluate


def create_config(directory):

    model_config = replace(
        ModelConfig(),
        vocab_size=512,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        pad_token_id=509,
        bos_token_id=510,
        eos_token_id=511,
    )

    return replace(
        TrainingConfig(),
        model_config=model_config,
        seq_len=16,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        total_train_tokens=512,
        eval_batches=2,
        eval_interval=100,
        checkpoint_interval=100,
        loss_chunk_size=7,
        diagnostics_enabled=False,
        checkpoint_dir=str(
            directory / "checkpoints"
        ),
        log_dir=str(directory / "logs"),
    )


def create_dataset(directory, seq_len):

    files = []

    tokens = np.arange(
        1025,
        dtype=np.int64,
    ) % 512

    tokens = tokens.astype("<u2")

    for index, values in enumerate(
        [tokens[:101], tokens[101:]]
    ):

        path = directory / f"tokens_{index}.bin"

        values.tofile(path)

        files.append(path)

    return BinaryTokenDataset(
        files,
        seq_len,
        vocab_size=512,
    )


def test_dataset():

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        dataset = create_dataset(
            directory,
            16,
        )

        assert dataset.total_tokens == 1025
        assert len(dataset) == 64

        inputs, targets = dataset[6]

        torch.testing.assert_close(
            inputs,
            torch.arange(96, 112),
        )

        torch.testing.assert_close(
            targets,
            torch.arange(97, 113),
        )


def test_batch_loader():

    with tempfile.TemporaryDirectory() as tmp:

        dataset = create_dataset(
            Path(tmp),
            16,
        )

        loader = SequentialBatchLoader(
            dataset,
            batch_size=2,
        )

        inputs, targets = loader.next_batch()

        assert inputs.shape == (2, 16)
        assert targets.shape == (2, 16)

        assert loader.cursor == 2

        torch.testing.assert_close(
            targets[:, :-1],
            inputs[:, 1:],
        )


def test_loader_resume():

    with tempfile.TemporaryDirectory() as tmp:

        dataset = create_dataset(
            Path(tmp),
            16,
        )

        loader = SequentialBatchLoader(
            dataset,
            2,
        )

        loader.next_batch()

        state = loader.state_dict()

        expected = loader.next_batch()

        restored = SequentialBatchLoader(
            dataset,
            2,
        )

        restored.load_state_dict(state)

        actual = restored.next_batch()

        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)


def create_trainer(directory):

    config = create_config(directory)

    dataset = create_dataset(
        directory,
        config.seq_len,
    )

    loader = SequentialBatchLoader(
        dataset,
        config.micro_batch_size,
    )

    validation = SequentialBatchLoader(
        dataset,
        config.micro_batch_size,
    )

    return Trainer(
        config,
        loader,
        validation,
    )


def test_training_step():

    with tempfile.TemporaryDirectory() as tmp:

        trainer = create_trainer(Path(tmp))

        before = (
            trainer.model.embedding.weight
            .detach().clone()
        )

        metrics = trainer.train_step()

        assert metrics["updated"]

        assert trainer.progress[
            "global_step"
        ] == 1

        assert trainer.progress[
            "tokens_seen"
        ] == 64

        assert not torch.equal(
            before,
            trainer.model.embedding.weight,
        )


def test_evaluation():

    with tempfile.TemporaryDirectory() as tmp:

        trainer = create_trainer(Path(tmp))

        result = evaluate(
            trainer.model,
            trainer.validation_loader,
            trainer.config,
            trainer.device_config,
        )

        assert result["validation_loss"] > 0
        assert result["perplexity"] > 1
        assert result["validation_tokens"] == 64

        assert trainer.model.training


def test_checkpoint_resume():

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        trainer = create_trainer(directory)

        trainer.train_step()

        path = trainer.save()

        trainer.train_step()

        expected = {
            name: parameter.detach().clone()
            for name, parameter
            in trainer.model.named_parameters()
        }

        restored = create_trainer(directory)

        restored.resume(path)

        assert restored.progress[
            "global_step"
        ] == 1

        restored.train_step()

        for name, parameter in (
            restored.model.named_parameters()
        ):

            torch.testing.assert_close(
                parameter,
                expected[name],
                atol=1e-6,
                rtol=1e-5,
            )


def test_end_to_end():

    with tempfile.TemporaryDirectory() as tmp:

        trainer = create_trainer(Path(tmp))

        result = trainer.fit(max_steps=3)

        assert result["global_step"] == 3
        assert result["tokens_seen"] == 192

        assert trainer.checkpoints.latest() is not None


def main():

    tests = [
        test_dataset,
        test_batch_loader,
        test_loader_resume,
        test_training_step,
        test_evaluation,
        test_checkpoint_resume,
        test_end_to_end,
    ]

    for test in tests:

        test()

        print(f"[PASS] {test.__name__}")

    print(
        f"\nTests passed: {len(tests)}/{len(tests)}"
    )


if __name__ == "__main__":
    main()
