
import json
import hashlib

import numpy as np

from tqdm import tqdm

from config import (
    TOKENIZED_DIR,
    TOKENIZER_FILE,
    TOKEN_DTYPE,
    OUTPUT_SHARD_TOKENS,
    TEXT_FIELD,
    VOCAB_SIZE,
)

from corpus import (
    iter_documents,
    is_validation_document,
)


class BinaryShardWriter:

    def __init__(self, output_dir):

        self.output_dir = output_dir
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if any(self.output_dir.glob("*.bin")):
            raise FileExistsError(
                f"Existing token shards in {output_dir}"
            )

        self.shard_index = 0
        self.current_tokens = 0
        self.total_tokens = 0
        self.documents = 0

        self.file = None
        self.shards = []

    def open_shard(self):

        filename = (
            f"tokens_{self.shard_index:06d}.bin"
        )

        self.file = (
            self.output_dir / filename
        ).open("wb", buffering=1024 * 1024)

        self.shards.append({
            "file": filename,
            "tokens": 0,
        })

        self.current_tokens = 0

    def close_shard(self):

        if self.file is not None:

            self.file.close()
            self.file = None

            self.shard_index += 1

    def write_document(self, tokens):

        if any(
            idx < 0 or idx >= VOCAB_SIZE
            for idx in tokens
        ):
            raise ValueError("Invalid token ID")

        data = np.asarray(
            tokens,
            dtype=TOKEN_DTYPE
        )

        position = 0

        while position < len(data):

            if self.file is None:
                self.open_shard()

            remaining = (
                OUTPUT_SHARD_TOKENS
                - self.current_tokens
            )

            count = min(
                remaining,
                len(data) - position
            )

            chunk = data[
                position:position + count
            ]

            self.file.write(chunk.tobytes())

            self.current_tokens += count
            self.total_tokens += count

            self.shards[-1]["tokens"] += count

            position += count

            if self.current_tokens == OUTPUT_SHARD_TOKENS:
                self.close_shard()

        self.documents += 1

    def close(self):

        self.close_shard()

    def get_metadata(self):

        return {
            "documents": self.documents,
            "total_tokens": self.total_tokens,
            "dtype": TOKEN_DTYPE,
            "shards": self.shards,
        }


def tokenize_corpus(tokenizer):

    train_writer = BinaryShardWriter(
        TOKENIZED_DIR / "train"
    )

    validation_writer = BinaryShardWriter(
        TOKENIZED_DIR / "validation"
    )

    try:

        for record in tqdm(
            iter_documents(),
            desc="Tokenizing corpus",
            unit="docs"
        ):

            text = record[TEXT_FIELD]

            tokens = tokenizer.encode(
                text,
                add_eos=True
            )

            if is_validation_document(text):

                validation_writer.write_document(
                    tokens
                )

            else:

                train_writer.write_document(
                    tokens
                )

    finally:

        train_writer.close()
        validation_writer.close()

    metadata = {
        "vocab_size": tokenizer.vocab_size,
        "special_tokens": tokenizer.special_tokens,

        "tokenizer_sha256": hashlib.sha256(
            TOKENIZER_FILE.read_bytes()
        ).hexdigest(),

        "train": train_writer.get_metadata(),

        "validation": (
            validation_writer.get_metadata()
        ),
    }

    metadata_file = TOKENIZED_DIR / "metadata.json"

    metadata_file.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2))

    return metadata
