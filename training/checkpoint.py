
import os
import random
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch


def capture_rng_state():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state):

    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"].cpu())

    if (
        state["cuda"] is not None
        and torch.cuda.is_available()
    ):

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )


class CheckpointManager:

    def __init__(
        self,
        directory,
        keep_last=3,
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.keep_last = keep_last

    def save(
        self,
        model,
        optimizer,
        scaler,
        config,
        loader,
        progress,
    ):

        step = progress["global_step"]

        destination = (
            self.directory
            / f"step_{step:08d}.pt"
        )

        temporary = destination.with_suffix(
            ".tmp"
        )

        state = {
            "format_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(config),
            "loader": loader.state_dict(),
            "progress": dict(progress),
            "rng": capture_rng_state(),
        }

        with temporary.open("wb") as file:

            torch.save(state, file)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, destination)

        self.prune()

        print(f"Checkpoint saved: {destination}")

        return destination

    def latest(self):

        checkpoints = sorted(
            self.directory.glob("step_*.pt")
        )

        return (
            checkpoints[-1]
            if checkpoints
            else None
        )

    def prune(self):

        checkpoints = sorted(
            self.directory.glob("step_*.pt")
        )

        for path in checkpoints[:-self.keep_last]:
            path.unlink()

    def load(
        self,
        path,
        model,
        optimizer,
        scaler,
        loader,
        config,
    ):

        # Only load trusted local checkpoints.
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if state["format_version"] != 1:
            raise ValueError(
                "Unsupported checkpoint format"
            )

        previous = state["config"]
        current = asdict(config)

        mutable_fields = {
            "log_interval",
            "eval_interval",
            "checkpoint_interval",
            "diagnostics_interval",
            "checkpoint_dir",
            "log_dir",
            "keep_last_checkpoints",
        }

        for key, value in previous.items():

            if key in mutable_fields:
                continue

            if current.get(key) != value:
                raise ValueError(
                    f"Checkpoint config mismatch: {key}"
                )

        model.load_state_dict(state["model"])

        optimizer.load_state_dict(
            state["optimizer"]
        )

        scaler.load_state_dict(state["scaler"])

        loader.load_state_dict(state["loader"])

        restore_rng_state(state["rng"])

        print(f"Resumed checkpoint: {path}")

        return state["progress"]
