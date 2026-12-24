
import hashlib
import json

from config import (
    CORPUS_DIR,
    TEXT_FIELD,
    RANDOM_SEED,
    VALIDATION_FRACTION,
)


def get_shards():
    shards = sorted(CORPUS_DIR.glob("*.jsonl"))

    if not shards:
        raise FileNotFoundError(
            f"No JSONL shards found in {CORPUS_DIR}"
        )

    return shards


def is_validation_document(text):
    hasher = hashlib.blake2b(digest_size=8)

    hasher.update(
        RANDOM_SEED.to_bytes(8, "little")
    )

    hasher.update(text.encode("utf-8"))

    value = int.from_bytes(
        hasher.digest(),
        "little"
    )

    threshold = int(
        VALIDATION_FRACTION * (2 ** 64)
    )

    return value < threshold


def iter_documents():
    for shard in get_shards():

        with shard.open(
            "r", encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(
                file, start=1
            ):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    text = record[TEXT_FIELD]

                    if not isinstance(text, str):
                        raise TypeError(
                            "Text must be a string"
                        )

                except Exception as exc:
                    raise ValueError(
                        f"Invalid record in "
                        f"{shard}:{line_number}"
                    ) from exc

                yield record


def iter_training_documents():
    for record in iter_documents():

        text = record[TEXT_FIELD]

        if not is_validation_document(text):
            yield text


def iter_validation_documents():
    for record in iter_documents():

        text = record[TEXT_FIELD]

        if is_validation_document(text):
            yield text
