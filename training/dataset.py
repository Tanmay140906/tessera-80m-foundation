
from bisect import bisect_right
from pathlib import Path
import hashlib

import numpy as np
import torch


class BinaryTokenDataset:

    def __init__(
        self,
        files,
        seq_len,
        vocab_size=32000,
    ):

        self.files = tuple(
            Path(path).resolve()
            for path in files
        )

        self.seq_len = seq_len
        self.vocab_size = vocab_size

        if not self.files:
            raise ValueError("No token files supplied")

        if seq_len <= 0:
            raise ValueError("Invalid sequence length")

        self.maps = []
        self.offsets = [0]

        fingerprint = hashlib.sha256()

        for path in self.files:

            size = path.stat().st_size

            if size == 0 or size % 2 != 0:
                raise ValueError(
                    f"Invalid uint16 token file: {path}"
                )

            mapped = np.memmap(
                path,
                dtype="<u2",
                mode="r",
            )

            self.maps.append(mapped)

            self.offsets.append(
                self.offsets[-1] + len(mapped)
            )

            fingerprint.update(
                f"{path.name}:{size}\n".encode()
            )

        self.fingerprint = fingerprint.hexdigest()

        self.total_tokens = self.offsets[-1]

        self.num_sequences = (
            (self.total_tokens - 1)
            // self.seq_len
        )

        if self.num_sequences <= 0:
            raise ValueError(
                "Dataset is smaller than one sequence"
            )

    def __len__(self):
        return self.num_sequences

    def read_tokens(self, start, count):

        if (
            start < 0
            or count <= 0
            or start + count > self.total_tokens
        ):
            raise IndexError("Token range out of bounds")

        result = np.empty(
            count,
            dtype=np.int64,
        )

        written = 0
        position = start

        while written < count:

            shard = bisect_right(
                self.offsets,
                position,
            ) - 1

            local_offset = (
                position - self.offsets[shard]
            )

            available = (
                len(self.maps[shard])
                - local_offset
            )

            take = min(
                count - written,
                available,
            )

            result[written:written + take] = (
                self.maps[shard][
                    local_offset:local_offset + take
                ]
            )

            position += take
            written += take

        return result

    def __getitem__(self, index):

        if not 0 <= index < len(self):
            raise IndexError("Sequence out of bounds")

        start = index * self.seq_len

        tokens = self.read_tokens(
            start,
            self.seq_len + 1,
        )

        tensor = torch.from_numpy(tokens)

        return tensor[:-1], tensor[1:]


class SequentialBatchLoader:

    def __init__(
        self,
        dataset,
        batch_size,
        pin_memory=False,
    ):

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        self.dataset = dataset
        self.batch_size = batch_size

        self.pin_memory = (
            pin_memory
            and torch.cuda.is_available()
        )

        self.cursor = 0

    def __len__(self):

        return len(self.dataset) // self.batch_size

    def next_batch(self):

        end = self.cursor + self.batch_size

        if end > len(self.dataset):
            raise StopIteration("Corpus exhausted")

        # Read the contiguous batch in one operation.
        start = (
            self.cursor
            * self.dataset.seq_len
        )

        count = (
            self.batch_size
            * self.dataset.seq_len
            + 1
        )

        tokens = torch.from_numpy(
            self.dataset.read_tokens(start, count)
        )

        inputs = tokens[:-1].reshape(
            self.batch_size,
            self.dataset.seq_len,
        ).contiguous()

        targets = tokens[1:].reshape(
            self.batch_size,
            self.dataset.seq_len,
        ).contiguous()

        if self.pin_memory:

            inputs = inputs.pin_memory()
            targets = targets.pin_memory()

        self.cursor = end

        return inputs, targets

    def reset(self):
        self.cursor = 0

    def state_dict(self):

        return {
            "cursor": self.cursor,
            "fingerprint": self.dataset.fingerprint,
            "seq_len": self.dataset.seq_len,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state):

        expected = self.state_dict()

        for key in (
            "fingerprint",
            "seq_len",
            "batch_size",
        ):

            if state[key] != expected[key]:
                raise ValueError(
                    f"Dataset state mismatch: {key}"
                )

        cursor = state["cursor"]

        if not 0 <= cursor <= len(self.dataset):
            raise ValueError("Invalid dataset cursor")

        self.cursor = cursor
