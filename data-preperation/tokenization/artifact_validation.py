import json
from pathlib import Path

import regex

from config import (
    TOKENIZER_NAME,
    TOKENIZER_VERSION,
    VOCAB_SIZE,
    SPECIAL_TOKENS,
)

from pretokenizer import PATTERN


class ArtifactValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ArtifactValidationError(message)


def validate_artifact(data):

    require(isinstance(data, dict), "Invalid artifact structure")

    required_fields = {
        "name",
        "version",
        "vocab_size",
        "normalization",
        "encoding",
        "pattern",
        "special_tokens",
        "merges",
        "vocab",
    }

    missing = required_fields - data.keys()

    require(not missing, f"Missing fields: {missing}")

    # 1. Metadata validation

    require(
        data["name"] == TOKENIZER_NAME,
        "Invalid tokenizer name"
    )

    require(
        data["version"] == TOKENIZER_VERSION,
        "Unsupported tokenizer version"
    )

    require(
        data["encoding"] == "utf-8",
        "Unsupported encoding"
    )

    require(
        data["normalization"] is None,
        "Unexpected normalization"
    )

    require(
        type(data["vocab_size"]) is int
        and data["vocab_size"] == VOCAB_SIZE,
        "Incorrect vocabulary size"
    )

    require(
        data["pattern"] == PATTERN,
        "Pretokenization pattern mismatch"
    )

    regex.compile(data["pattern"])

    # 2. Special-token validation

    special_tokens = data["special_tokens"]

    require(
        isinstance(special_tokens, dict),
        "Invalid special-token mapping"
    )

    require(
        all(type(idx) is int for idx in special_tokens.values()),
        "Special-token IDs must be integers"
    )

    require(
        special_tokens == SPECIAL_TOKENS,
        "Special-token configuration mismatch"
    )

    special_ids = set(special_tokens.values())

    require(
        len(special_ids) == len(special_tokens),
        "Duplicate special-token IDs"
    )

    ordinary_size = VOCAB_SIZE - len(special_tokens)

    require(
        special_ids == set(range(ordinary_size, VOCAB_SIZE)),
        "Incorrect special-token ID range"
    )

    # 3. Merge validation

    merges = data["merges"]

    require(isinstance(merges, list), "Invalid merge list")

    expected_merges = ordinary_size - 256

    require(
        len(merges) == expected_merges,
        f"Expected {expected_merges} merges"
    )

    reconstructed = {
        idx: bytes([idx])
        for idx in range(256)
    }

    seen_pairs = set()
    seen_bytes = set(reconstructed.values())

    for expected_id, entry in enumerate(merges, start=256):

        require(
            isinstance(entry, list) and len(entry) == 3,
            f"Invalid merge entry: {entry}"
        )

        require(
            all(type(x) is int for x in entry),
            f"Non-integer merge entry: {entry}"
        )

        left, right, token_id = entry
        pair = (left, right)

        require(
            token_id == expected_id,
            f"Non-contiguous merge ID: {token_id}"
        )

        require(
            left in reconstructed and right in reconstructed,
            f"Invalid parent reference: {entry}"
        )

        require(
            pair not in seen_pairs,
            f"Duplicate merge pair: {pair}"
        )

        value = reconstructed[left] + reconstructed[right]

        require(
            value not in seen_bytes,
            f"Duplicate byte sequence at ID {token_id}"
        )

        reconstructed[token_id] = value

        seen_pairs.add(pair)
        seen_bytes.add(value)

    # 4. Serialized vocabulary validation

    stored_vocab = data["vocab"]

    require(
        isinstance(stored_vocab, dict),
        "Invalid vocabulary structure"
    )

    require(
        len(stored_vocab) == ordinary_size,
        "Incorrect ordinary vocabulary size"
    )

    require(
        set(stored_vocab) == {
            str(idx) for idx in range(ordinary_size)
        },
        "Missing or unexpected vocabulary IDs"
    )

    for idx, expected_bytes in reconstructed.items():

        hex_value = stored_vocab[str(idx)]

        require(
            isinstance(hex_value, str),
            f"Invalid vocabulary value at ID {idx}"
        )

        try:
            actual_bytes = bytes.fromhex(hex_value)

        except ValueError as exc:
            raise ArtifactValidationError(
                f"Invalid hexadecimal value at ID {idx}"
            ) from exc

        require(
            actual_bytes == expected_bytes,
            f"Vocabulary mismatch at ID {idx}"
        )

    # 5. Complete ID-space validation

    ordinary_ids = set(reconstructed)

    require(
        not ordinary_ids.intersection(special_ids),
        "Ordinary and special-token ID collision"
    )

    require(
        ordinary_ids | special_ids == set(range(VOCAB_SIZE)),
        "Incomplete token ID space"
    )

    return {
        "status": "PASS",
        "name": data["name"],
        "version": data["version"],
        "vocab_size": VOCAB_SIZE,
        "base_tokens": 256,
        "learned_tokens": len(merges),
        "ordinary_tokens": ordinary_size,
        "special_tokens": len(special_tokens),
        "unique_byte_sequences": len(seen_bytes),
        "contiguous_ids": True,
        "valid_parent_references": True,
        "serialized_vocab_matches": True,
    }


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        require(
            key not in result,
            f"Duplicate JSON key: {key}"
        )

        result[key] = value

    return result


def load_validated_artifact(path):

    path = Path(path)

    data = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )

    validate_artifact(data)

    return data


if __name__ == "__main__":

    path = (
        Path(__file__).resolve().parent
        / "artifacts"
        / "tokenizer.json"
    )

    data = load_validated_artifact(path)

    report = validate_artifact(data)

    print(json.dumps(report, indent=4))