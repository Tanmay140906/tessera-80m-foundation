
import json
import time

from collections import Counter

from tqdm import tqdm

from config import (
    VALIDATION_FILE,
    TEXT_FIELD,
    VOCAB_SIZE,
    SPECIAL_TOKENS,
)

from pretokenizer import pretokenize_bytes

from reference_bpe import (
    ReferenceBPE,
    merge_pairs,
)

from optimized_bpe import OptimizedBPE

from tokenizer import TesseraTokenizer


def test_bpe_implementations():

    documents = [
        "Hello world!",
        "Hello Hello Hello",
        "aaaaa aaaaa",
        "abababab",
        "Python is a language.",
        "Python is useful.",
        "  spaces  ",
        "\n\n\n",
        "నమస్కారం",
        "Hello 🚀",
    ]

    frequencies = Counter()

    for document in documents:

        frequencies.update(
            pretokenize_bytes(document)
        )

    reference = ReferenceBPE(num_merges=100)
    optimized = OptimizedBPE(num_merges=100)

    reference_merges = reference.train(
        frequencies.items()
    )

    optimized_merges = optimized.train(
        frequencies.items()
    )

    assert list(reference_merges.items()) == list(
        optimized_merges.items()
    ), "Merge-order mismatch"

    assert merge_pairs(
        [97, 97, 97, 97, 97],
        (97, 97),
        256
    ) == (256, 256, 97)

    tokenizer = TesseraTokenizer(
        reference_merges
    )

    for document in documents:

        encoded = tokenizer.encode(document)
        decoded = tokenizer.decode(encoded)

        assert decoded == document

    print("Reference and optimized BPE tests passed.")


def validate_tokenizer(tokenizer):

    samples = [
        "",
        "a",
        "Hello world!",
        "aaaaaaa",
        "  leading spaces",
        "trailing spaces  ",
        "\n\n\n",
        "\t\tindentation",
        "def forward(self):\n    return x",
        "https://example.com?id=123",
        "1234567890",
        "2 + 2 = 4",
        "నమస్కారం",
        "नमस्ते दुनिया",
        "你好世界",
        "Hello 🚀🌍",
        "café",
        "e\u0301",
        "<|eos|>",
    ]

    for text in samples:

        tokens = tokenizer.encode(text)

        assert tokenizer.decode(tokens) == text

        assert all(
            0 <= idx < VOCAB_SIZE
            for idx in tokens
        )

    eos = SPECIAL_TOKENS["<|eos|>"]

    assert tokenizer.encode(
        "", add_eos=True
    ) == [eos]

    assert tokenizer.decode([eos]) == ""

    stats = {
        "documents": 0,
        "bytes": 0,
        "tokens": 0,
        "roundtrip_failures": 0,
    }

    start_time = time.perf_counter()

    with VALIDATION_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        for line in tqdm(
            file,
            desc="Validating tokenizer",
            unit="docs"
        ):

            record = json.loads(line)
            text = record[TEXT_FIELD]

            tokens = tokenizer.encode(text)
            decoded = tokenizer.decode(tokens)

            if decoded != text:

                stats["roundtrip_failures"] += 1

                raise AssertionError(
                    "Validation round-trip failed"
                )

            assert all(
                0 <= idx < VOCAB_SIZE
                for idx in tokens
            )

            stats["documents"] += 1
            stats["bytes"] += len(
                text.encode("utf-8")
            )

            stats["tokens"] += len(tokens)

    elapsed = time.perf_counter() - start_time

    stats["elapsed_seconds"] = elapsed

    stats["bytes_per_token"] = (
        stats["bytes"] / max(stats["tokens"], 1)
    )

    stats["tokens_per_second"] = (
        stats["tokens"] / max(elapsed, 1e-9)
    )

    stats["compression_ratio"] = (
        stats["bytes"] / max(stats["tokens"], 1)
    )

    print(json.dumps(stats, indent=2))

    return stats
