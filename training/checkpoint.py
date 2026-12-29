
import os
import random
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch

import hashlib
import shutil
import tempfile
import time
import json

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

    @staticmethod
    def sha256(path):

        digest = hashlib.sha256()

        with open(path, "rb") as file:

            while True:

                chunk = file.read(8 * 1024 * 1024)

                if not chunk:
                    break

                digest.update(chunk)

        return digest.hexdigest()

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

        temporary = destination.with_suffix(".part")

        checksum_path = destination.with_suffix(
            ".sha256"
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

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Serialize to local storage first.
        with tempfile.TemporaryDirectory(
            prefix="tessera_checkpoint_"
        ) as directory:

            local_path = (
                Path(directory) / destination.name
            )

            print(
                f"Serializing checkpoint {step} locally...",
                flush=True
            )

            with local_path.open("wb") as file:

                torch.save(state, file)

                file.flush()

                os.fsync(file.fileno())

            expected_size = local_path.stat().st_size

            expected_hash = self.sha256(local_path)

            print(
                f"Local checkpoint size: "
                f"{expected_size / 2**20:.2f} MiB",
                flush=True
            )

            print(
                f"SHA-256: {expected_hash}",
                flush=True
            )

            # Retry copying to persistent storage.
            for attempt in range(1, 4):

                try:

                    print(
                        f"Drive save attempt {attempt}/3",
                        flush=True
                    )

                    if destination.exists():

                        if (
                            destination.stat().st_size
                            == expected_size
                            and self.sha256(destination)
                            == expected_hash
                        ):

                            print(
                                "Identical checkpoint already saved.",
                                flush=True
                            )

                            break

                        raise FileExistsError(
                            f"Refusing to overwrite an "
                            f"existing checkpoint: {destination}"
                        )

                    with local_path.open("rb") as source:

                        with temporary.open("wb") as target:

                            shutil.copyfileobj(
                                source,
                                target,
                                length=8 * 1024 * 1024
                            )

                            target.flush()

                            os.fsync(target.fileno())

                    # Verify temporary Drive file.
                    if temporary.stat().st_size != expected_size:

                        raise IOError(
                            "Checkpoint size mismatch"
                        )

                    if self.sha256(temporary) != expected_hash:

                        raise IOError(
                            "Checkpoint checksum mismatch"
                        )

                    os.replace(
                        temporary,
                        destination
                    )

                    # Verify final destination.
                    if not destination.is_file():

                        raise IOError(
                            "Final checkpoint missing"
                        )

                    if destination.stat().st_size != expected_size:

                        raise IOError(
                            "Final checkpoint size mismatch"
                        )

                    if self.sha256(destination) != expected_hash:

                        raise IOError(
                            "Final checkpoint checksum mismatch"
                        )

                    break

                except OSError as error:

                    print(
                        f"Checkpoint save error: {error}",
                        flush=True
                    )

                    if attempt == 3:
                        raise

                    time.sleep(5)

            checksum_path.write_text(
                expected_hash + "\n",
                encoding="utf-8"
            )

            audit_record = {
                "timestamp": time.time(),
                "step": step,
                "path": str(destination),
                "size_bytes": expected_size,
                "sha256": expected_hash,
                "status": "verified"
            }

            audit_path = (
                self.directory
                / "checkpoint_audit.jsonl"
            )

            with audit_path.open(
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(audit_record) + "\n"
                )

                file.flush()

                os.fsync(file.fileno())

        print(
            f"Checkpoint saved and verified: "
            f"{destination}",
            flush=True
        )

        # NO AUTOMATIC CHECKPOINT DELETION.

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
